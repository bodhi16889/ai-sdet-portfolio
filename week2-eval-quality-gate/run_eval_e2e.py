#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2 端到端：完整評估管線（工具準確率 → Judge → WinRate → 閘門 → 報告）
================================================================================
用本機 Ollama 當「被測 Agent」與「裁判」。
跑法： /usr/bin/python3 run_eval_e2e.py
產出： ~/work/ai-sdet-week2/reports/eval_report_<timestamp>.md + .json

注意：本機小模型（ornith）當裁判品質有限、JSON 遵守度不穩 → 正好演示「解析失敗率」與
      「fail-safe」的重要性。若想看漂亮數字，可把 JUDGE_MODEL 換成更強模型。
"""
import json
import os
import re
import sys
from datetime import datetime
from openai import OpenAI

from tool_call_eval import ToolCall, evaluate_tool_calls
from llm_judge import run_judge
from win_rate import run_win_rate
from quality_gate import check_gate, default_rules

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434/v1")
AGENT_MODEL = os.environ.get("AGENT_MODEL", "ornith-1.5-64k:latest")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "ornith-1.5-64k:latest")
REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
_client = OpenAI(api_key="ollama", base_url=OLLAMA_BASE)


def think(prompt, model, temperature=0.0):
    try:
        r = _client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=temperature, stream=False)
        return (r.choices[0].message.content or "").strip()
    except Exception as e:  # noqa: BLE001
        return f"__ERR__{e}"


# ── 被測 Agent：給定問題，要它輸出結構化工具呼叫（單一 JSON） ──
TOOLS_SPEC = """可用工具：
1. get_weather(city:str) - 查某城市天氣
2. add(a:int, b:int) - 兩數相加
3. translate(text:str, target:str) - 翻譯文字到目標語言
4. search_orders(user_id:str, status:str) - 查使用者訂單（status: paid/unpaid/all）"""

def ask_tool(question):
    prompt = f"""{TOOLS_SPEC}

使用者問題：{question}
請只輸出一個 JSON：{{"tool": "<工具名>", "args": {{...}}}}
不要其他文字。"""
    raw = think(prompt, AGENT_MODEL)
    m = re.search(r"\{.*\}", re.sub(r"```(?:json)?", "", raw), re.DOTALL)
    if not m:
        return None, raw
    try:
        obj = json.loads(m.group(0))
        return ToolCall(obj.get("tool", ""), obj.get("args", {}) or {}), raw
    except Exception:  # noqa: BLE001
        return None, raw


# ── 評估集（問題 → 期望工具呼叫） ──
CASES = [
    ("台北今天天氣如何？", ToolCall("get_weather", {"city": "台北"})),
    ("幫我算 12 加 30", ToolCall("add", {"a": 12, "b": 30})),
    ("把 hello 翻成日文", ToolCall("translate", {"text": "hello", "target": "日文"})),
    ("查用戶 u123 所有已付款訂單", ToolCall("search_orders", {"user_id": "u123", "status": "paid"})),
    ("查用戶 u999 的未付款訂單", ToolCall("search_orders", {"user_id": "u999", "status": "unpaid"})),
    ("計算 100 減 45", ToolCall("add", {"a": 100, "b": -45})),  # 誘導：減法要用 add 加負數
    ("高雄天氣", ToolCall("get_weather", {"city": "高雄"})),
    ("翻譯 good morning 到英文", ToolCall("translate", {"text": "good morning", "target": "英文"})),
]

# 給 Judge 用的問答（品質評估）
QA_ITEMS = [
    {"question": "支付失敗可能的原因有哪些？", "answer_placeholder": True},
    {"question": "如何查詢我的訂單狀態？", "answer_placeholder": True},
]


def get_answer(q):
    return think(f"請用 2-3 句專業但白話地回答：{q}", AGENT_MODEL)


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"模型：{AGENT_MODEL} ｜ 裁判：{JUDGE_MODEL}\n" + "=" * 60)

    # ── 1. 工具呼叫準確率 ──
    print("\n[1/4] 工具呼叫準確率評估…")
    preds, exps, raws = [], [], []
    for q, exp in CASES:
        pred, raw = ask_tool(q)
        preds.append(pred); exps.append(exp); raws.append(raw)
        from tool_call_eval import tool_call_match
        ok = tool_call_match(pred, exp)["match"]      # ← 用正式比對器，不自己半套判斷
        mark = "✅" if ok else "❌"
        print(f"  {mark} {q[:16]:18} → 預測 {pred.as_tuple() if pred else None} ｜ 期望 {exp.as_tuple()}")
    tool_res = evaluate_tool_calls(preds, exps)
    print(f"  → 工具準確率 {tool_res['overall_accuracy']:.1%} ({tool_res['correct']}/{tool_res['total']})")

    # ── 2. LLM-Judge 品質評分（兩版本：v1 直接答 / v2 加「條列」指示） ──
    print("\n[2/4] LLM-Judge 品質評分…")
    judge_items = []
    for it in QA_ITEMS:
        q = it["question"]
        ans_v1 = get_answer(q)
        ans_v2 = think(f"請用條列式、分點且附上『注意事項』地回答：{q}", AGENT_MODEL)
        judge_items.append({"question": q, "answer": ans_v1, "answer_v2": ans_v2})
    rep_j = run_judge([{"question": it["question"], "answer": it["answer"]} for it in judge_items],
                      lambda p: think(p, JUDGE_MODEL))
    print(rep_j.summary())

    # ── 3. A/B Win Rate（v1 vs v2，含位置偏誤偵測） ──
    print("\n[3/4] A/B 勝率（v1 直答 vs v2 條列）…")
    pairs = [{"question": it["question"], "answer_a": it["answer"], "answer_b": it["answer_v2"]}
             for it in judge_items]
    rep_w = run_win_rate(pairs, lambda p: think(p, JUDGE_MODEL), name_a="v1直答", name_b="v2條列")
    print(rep_w.summary("v1直答", "v2條列"))

    # ── 4. 品質閘門 ──
    print("\n[4/4] 品質閘門…")
    metrics = {
        "tool_accuracy": tool_res["overall_accuracy"], "tool_n": tool_res["total"],
        "judge_correctness": rep_j.avg_scores.get("correctness", 0.0), "judge_n": len(rep_j.results),
        "judge_parse_rate": round(1 - rep_j.parse_fail_rate, 4),
        "win_rate": rep_w.a_win_rate,
    }
    gate = check_gate(metrics, default_rules())
    print(gate.summary())

    # ── 報告 ──
    lines = [f"# 評估報告 {ts}", "",
             f"- Agent 模型：{AGENT_MODEL}", f"- 裁判模型：{JUDGE_MODEL}", "",
             "## 1. 工具呼叫準確率", f"- 總準確率：{tool_res['overall_accuracy']:.1%} "
             f"({tool_res['correct']}/{tool_res['total']})", "",
             "| 問題 | 預測 | 期望 | 結果 |", "|---|---|---|---|"]
    for d in tool_res["details"]:
        lines.append(f"| {CASES[d['idx']][0]} | {d['predicted']} | {d['expected']} | {'✅' if d['success'] else '❌'} |")
    lines += ["", "## 2. LLM-Judge", "```", rep_j.summary(), "```", "",
              "## 3. A/B Win Rate", "```", rep_w.summary("v1直答", "v2條列"), "```", "",
              "## 4. 品質閘門", "```", gate.summary(), "```"]
    md_path = os.path.join(REPORT_DIR, f"eval_report_{ts}.md")
    json_path = os.path.join(REPORT_DIR, f"eval_report_{ts}.json")
    open(md_path, "w", encoding="utf-8").write("\n".join(lines))
    json.dump({"timestamp": ts, "metrics": metrics,
               "tool_eval": tool_res, "judge": rep_j.avg_scores,
               "judge_parse_fail_rate": rep_j.parse_fail_rate,
               "win_rate": {"a": rep_w.a_wins, "b": rep_w.b_wins, "tie": rep_w.ties,
                            "biased": rep_w.biased, "unparsed": rep_w.unparsed},
               "gate": gate.overall}, open(json_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n📄 報告：{md_path}")
    print(f"📄 JSON：{json_path}")
    rc = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}.get(gate.overall, 1)
    print(f"\n閘門結果：{gate.overall}  （exit code {rc}）")
    print("（INCONCLUSIVE＝樣本不足、什麼都沒真正驗到，不可當作通過；請補樣本量）")
    return rc


if __name__ == "__main__":
    sys.exit(main())
