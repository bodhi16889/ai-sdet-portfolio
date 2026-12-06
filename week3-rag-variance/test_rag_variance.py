#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週3：RAG 度量指標的單元測試（純函式、確定性、不打 LLM/網路）
跑法： /usr/bin/python3 test_rag_variance.py
"""
from rag_variance import (
    jaccard, ngram_overlap, answer_similarity, pairwise_similarity,
    hit_at_k, retrieval_fingerprint, retrieval_stable, rank_of_golden,
    context_chars,
)

PASS, FAIL = 0, 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ✅ {name}")
    else: FAIL += 1; print(f"  ❌ {name}  {detail}")


def test_similarity():
    print("\n[① 相似度指標]")
    check("完全相同→1.0", jaccard("門號轉帳限額", "門號轉帳限額") == 1.0)
    check("完全不同→近 0", jaccard("門號轉帳", "庫存管理系統") < 0.2, jaccard("門號轉帳", "庫存管理系統"))
    check("部分重疊在中間", 0.2 < jaccard("門號轉帳限額", "門號綁定限額") < 0.9,
          jaccard("門號轉帳限額", "門號綁定限額"))
    check("ngram 同字→1.0", ngram_overlap("ABC交易成功", "ABC交易成功") == 1.0)
    check("ngram 完全不同→0", ngram_overlap("ABCDEF", "123456") < 0.1)
    # 空字串邊界
    check("兩空字串 jaccard→1.0", jaccard("", "") == 1.0)
    check("一空一非空→0", jaccard("", "有內容") == 0.0)
    # 綜合相似度介於 0~1
    s = answer_similarity("線上支付成功碼 0001", "線上支付成功碼為 0001")
    check("綜合相似度 0~1 且偏高", 0.5 < s <= 1.0, s)


def test_pairwise():
    print("\n[② 變異度統計]")
    # 3 個幾乎相同的答案 → mean 高
    same = ["交易成功代碼是 0001", "交易成功代碼是 0001", "交易成功代碼是 0001"]
    r = pairwise_similarity(same)
    check("三個相同答案→mean=1.0", r["mean"] == 1.0, r)
    check("n_pairs=3 (C(3,2))", r["n_pairs"] == 3, r)
    # 3 個差異大的答案 → mean 低
    diff = ["交易成功代碼 0001", "門號轉帳限額五萬元", "庫存不足請補貨"]
    r2 = pairwise_similarity(diff)
    check("差異大答案→mean 明顯低於相同組", r2["mean"] < 0.5, r2["mean"])
    # 單筆
    r3 = pairwise_similarity(["只有一個答案"])
    check("單筆→mean=1.0 n_pairs=0", r3["mean"] == 1.0 and r3["n_pairs"] == 0, r3)
    # 空
    r4 = pairwise_similarity([])
    check("空清單不崩", r4["n"] == 0, r4)


def test_hit():
    print("\n[③ 檢索命中（hit@k）]")
    hits = [
        {"doc": "ICP_中心端_App介接規格書_v1.4.3b.pdf", "page": 72, "score": 0.738, "text": "P00018..."},
        {"doc": "其他.pdf", "page": 10, "score": 0.5, "text": "x"},
    ]
    r = hit_at_k(hits, "中心端", 72)
    check("黃金片段在第1名→hit rank=1", r["hit"] and r["rank"] == 1, r)
    r2 = hit_at_k(hits, "中心端", 99)
    check("黃金頁不存在→hit=False", not r2["hit"] and r2["rank"] is None, r2)
    # 排在第3
    hits3 = hits + [{"doc": "第三.pdf", "page": 5, "score": 0.4, "text": "y"}]
    r3 = hit_at_k(hits3, "中心端", 72)
    check("命中rank=1 仍正確", r3["rank"] == 1, r3)


def test_retrieval_stability():
    print("\n[④ 檢索可重現性]")
    runs = [
        [{"doc": "a.pdf", "page": 1, "score": 0.9, "text": "x"}],
        [{"doc": "a.pdf", "page": 1, "score": 0.9, "text": "x"}],
        [{"doc": "a.pdf", "page": 1, "score": 0.9, "text": "x"}],
    ]
    fps = [retrieval_fingerprint(r) for r in runs]
    r = retrieval_stable(fps)
    check("三次相同→stable", r["stable"] and r["distinct"] == 1, r)
    # 分數微飄
    runs2 = runs[:2] + [[{"doc": "a.pdf", "page": 1, "score": 0.900001, "text": "x"}]]
    fps2 = [retrieval_fingerprint(r) for r in runs2]
    r2 = retrieval_stable(fps2)
    check("分數第6位飄→抓到不穩", not r2["stable"], r2)


def test_context():
    print("\n[⑤ 上下文稀釋 / 字數]")
    hits = [
        {"doc": "x.pdf", "page": 5, "score": 0.9, "text": "一" * 100},
        {"doc": "y.pdf", "page": 9, "score": 0.8, "text": "二" * 50},
    ]
    check("context 字數=150", context_chars(hits) == 150, context_chars(hits))
    check("黃金 x p5 在 rank1", rank_of_golden(hits, "x", 5) == 1)
    check("黃金不存在→rank0", rank_of_golden(hits, "z", 1) == 0)


if __name__ == "__main__":
    test_similarity()
    test_pairwise()
    test_hit()
    test_retrieval_stability()
    test_context()
    print(f"\n===== 結果：{PASS} PASS / {FAIL} FAIL =====")
    import sys; sys.exit(FAIL)
