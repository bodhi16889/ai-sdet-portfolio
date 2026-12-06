#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週3 端到端：icash-rag 非確定性基線量測
==========================================
用真實的 icash-rag（~/work/icash-rag）做三件事：
  A. 檢索可重現性：同查詢檢索 N 次，結果是否完全一致（應該 100%，因為 search 是確定性的）
  B. 生成變異度：同查詢、同片段，生成 N 次，答案相似度（temperature 的影響 → 非確定性核心）
  C. 上下文稀釋：k 從 2 增到 12，黃金片段排名是否下滑、字數是否爆量
  D. hit@k：黃金片段是否在 top-k（檢索正確性）

跑法： env -u PYTHONPATH RAG_EMBED_PROVIDER=ollama /usr/bin/python3 run_rag_baseline.py
產出： ~/work/ai-sdet-week3/reports/rag_baseline_<ts>.md + .json
"""
import json
import os
import sys
import urllib.request
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RAG_DIR = os.path.expanduser("~/work/icash-rag")
sys.path.insert(0, RAG_DIR)
sys.path.insert(0, HERE)
import rag_tool  # noqa: E402
from rag_variance import (  # noqa: E402
    pairwise_similarity, hit_at_k, retrieval_fingerprint, retrieval_stable,
    rank_of_golden, context_chars,
)

PDF_DIR = os.environ.get("RAG_PDF_DIR") or os.path.expanduser("~/webtest/T4測試工具")
OLLAMA = "http://127.0.0.1:11434/api/generate"
REPORT_DIR = os.path.join(HERE, "reports")

# golden set：查詢 → (檔名關鍵字, 正確頁碼)。頁碼經人工看內容確認（非拿系統輸出當答案）
GOLDEN = [
    {"q": "P00018 TWQR 互動式欄位", "doc_kw": "中心端", "page": 72},
    {"q": "門號轉帳 限額", "doc_kw": "中心端", "page": 66},
    {"q": "線上支付 成功代碼", "doc_kw": "中心端", "page": 188},
]
N_RETRIEVAL = 3      # 檢索重複次數
N_GENERATION = 3     # 每組生成次數


def gen(prompt, model, temperature, seed=None):
    # 測非確定性時不可固定 seed：temp=0 給固定 seed 保持可重現；temp>0 不給 seed 讓它自然變異
    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False, "options": options,
    }).encode()
    req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"].strip()


def build_prompt(query, hits):
    ctx = "\n\n".join(f"（來源 {h['doc']} 第 {h['page']} 頁）\n{h['text']}" for h in hits)
    return ("你是 icash Pay 規格書助理。只根據下面節錄回答，不要補充節錄以外的內容。\n"
            "每個結論後面用（檔名 p.頁碼）標註來源；節錄裡找不到答案就回答「規格書節錄中沒有這項資訊」。\n\n"
            f"【節錄】\n{ctx}\n\n【問題】{query}")


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    rag_tool.configure(PDF_DIR, RAG_DIR, provider="ollama")
    model = os.environ.get("RAG_OLLAMA_MODEL", "gemma3:4b")  # 快模型；正式可換 ornith
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"RAG=icash-rag 生成模型={model}\n" + "=" * 64)
    result = {"timestamp": ts, "model": model, "cases": []}

    for g in GOLDEN:
        q = g["q"]
        print(f"\n【查詢】{q}")

        # ── A. 檢索可重現性 ──
        fps = [retrieval_fingerprint(rag_tool.search(q, k=6)) for _ in range(N_RETRIEVAL)]
        stab = retrieval_stable(fps)
        print(f"  A. 檢索可重現：{'✅ 穩定' if stab['stable'] else '⚠️ 不穩'} "
              f"({stab['n_runs']} 次, distinct={stab['distinct']})")

        # ── D. hit@k ──
        hits6 = rag_tool.search(q, k=6)
        ht = hit_at_k(hits6, g["doc_kw"], g["page"])
        print(f"  D. hit@6：{'✅' if ht['hit'] else '❌'} rank={ht['rank']} "
              f"(黃金 {g['doc_kw']} p.{g['page']})")

        # ── C. 上下文稀釋（k=2,6,12 追蹤黃金排名）──
        dilution = {}
        for k in (2, 6, 12):
            hk = rag_tool.search(q, k=k)
            dilution[k] = {"golden_rank": rank_of_golden(hk, g["doc_kw"], g["page"]),
                           "context_chars": context_chars(hk)}
        print("  C. 上下文稀釋：" + "  ".join(
            f"k={k}:rank={v['golden_rank']}({v['context_chars']}字)" for k, v in dilution.items()))

        # ── B. 生成變異度（temp=0 vs temp=0.7，各 N 次）──
        prompt = build_prompt(q, hits6)
        genres = {}
        for temp in (0.0, 0.7):
            # temp=0 給固定 seed（可重現基線）；temp>0 不給 seed（暴露真實變異）
            answers = [gen(prompt, model, temp, seed=(42 if temp == 0.0 else None))
                       for _ in range(N_GENERATION)]
            var = pairwise_similarity(answers)
            genres[temp] = {"variance": var, "sample": answers[0][:120]}
            print(f"  B. 生成 temp={temp}：相似度 mean={var['mean']} "
                  f"(min={var['min']}/max={var['max']}, {var['n']} 次)")

        result["cases"].append({"query": q, "retrieval_stable": stab, "hit@6": ht,
                                "dilution": dilution,
                                "generation": {str(k): v for k, v in genres.items()}})

    # ── 總結 ──
    stable_all = all(c["retrieval_stable"]["stable"] for c in result["cases"])
    hit_all = all(c["hit@6"]["hit"] for c in result["cases"])
    t0 = [c["generation"]["0.0"]["variance"]["mean"] for c in result["cases"]]
    t7 = [c["generation"]["0.7"]["variance"]["mean"] for c in result["cases"]]
    avg0 = round(sum(t0) / len(t0), 4)
    avg7 = round(sum(t7) / len(t7), 4)
    result["summary"] = {"retrieval_stable_all": stable_all, "hit_all": hit_all,
                         "gen_mean_temp0": avg0, "gen_mean_temp0.7": avg7}

    print("\n" + "=" * 64)
    print(f"總結：檢索全部可重現={stable_all} ｜ 全部 hit@6={hit_all}")
    print(f"      生成相似度 mean(temp=0)={avg0}  mean(temp=0.7)={avg7}")
    print(f"      → {'temp 提高明顯降相似度＝非確定性放大' if avg7 < avg0 - 0.05 else '差距不顯著（模型本身偏確定）'}")

    lines = [f"# icash-rag 非確定性基線 {ts}", "",
             f"- 生成模型：{model}｜檢索重複 {N_RETRIEVAL} 次｜生成重複 {N_GENERATION} 次", "",
             "## 總結", f"- 檢索全部可重現：{stable_all}", f"- hit@6 全中：{hit_all}",
             f"- 生成相似度 mean(temp=0)：{avg0}", f"- 生成相似度 mean(temp=0.7)：{avg7}", "",
             "## 逐題", "| 查詢 | 檢索穩 | hit@6 | 稀釋(rank k=2/6/12) | temp0 相似度 | temp0.7 相似度 |",
             "|---|---|---|---|---|---|"]
    for c in result["cases"]:
        d = c["dilution"]
        lines.append(f"| {c['query']} | {c['retrieval_stable']['stable']} | "
                     f"{c['hit@6']['rank']} | {d[2]['golden_rank']}/{d[6]['golden_rank']}/{d[12]['golden_rank']} | "
                     f"{c['generation']['0.0']['variance']['mean']} | {c['generation']['0.7']['variance']['mean']} |")
    md = os.path.join(REPORT_DIR, f"rag_baseline_{ts}.md")
    js = os.path.join(REPORT_DIR, f"rag_baseline_{ts}.json")
    open(md, "w", encoding="utf-8").write("\n".join(lines))
    json.dump(result, open(js, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n📄 {md}\n📄 {js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
