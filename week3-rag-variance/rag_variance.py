#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週3 模組 A：RAG 非確定性度量指標（純函式，確定性、可單元測試）
====================================================================
RAG 的品質有兩個獨立的失效面，必須分開量：
  1. 檢索（retrieval）：抓到的片段對不對 → 這是「確定性」的，應 100% 可重現
  2. 生成（generation）：同一組片段，答案穩不穩 → 這是「非確定性」的核心

把兩者混在一起測，就分不清「是檢索錯還是生成飄」。本模組只提供純量測函式。
"""
import re
from collections import Counter
from typing import List, Dict, Any, Sequence


# ─────────────────────────────────────────────────────────────
# 文字相似度：判斷「同一問題 N 次答案有多接近」
# ─────────────────────────────────────────────────────────────
def _tokens(text: str) -> List[str]:
    """中文 bigram + ASCII 詞（與 rag.py 的 kw 單位一致，避免分詞依賴）。"""
    text = text or ""
    ascii_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", text.lower())
    cjk = re.sub(r"[^\u4e00-\u9fff]", "", text)
    bigrams = [cjk[i:i + 2] for i in range(len(cjk) - 1)]
    return ascii_words + bigrams


def jaccard(a: str, b: str) -> float:
    """token 集合的 Jaccard 相似度 0~1。"""
    sa, sb = set(_tokens(a)), set(_tokens(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def ngram_overlap(a: str, b: str, n: int = 3) -> float:
    """字元 n-gram 的重疊率 0~1（對長度差異較敏感，補 Jaccard 之不足）。"""
    a, b = (a or ""), (b or "")
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0
    ca = Counter(a[i:i + n] for i in range(len(a) - n + 1))
    cb = Counter(b[i:i + n] for i in range(len(b) - n + 1))
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / union if union else 1.0


def answer_similarity(a: str, b: str) -> float:
    """綜合相似度：Jaccard 與 char-trigram 取平均，比單一指標穩。"""
    return round((jaccard(a, b) + ngram_overlap(a, b)) / 2, 4)


# ─────────────────────────────────────────────────────────────
# 變異度統計：N 個答案兩兩比對
# ─────────────────────────────────────────────────────────────
def pairwise_similarity(samples: Sequence[str]) -> Dict[str, float]:
    """回 {mean, min, max, n, n_pairs}。mean 越高＝答案越穩定（變異越小）。"""
    n = len(samples)
    if n < 2:
        return {"mean": 1.0 if n == 1 else 0.0, "min": 1.0, "max": 1.0,
                "n": n, "n_pairs": 0}
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(answer_similarity(samples[i], samples[j]))
    return {"mean": round(sum(sims) / len(sims), 4),
            "min": round(min(sims), 4), "max": round(max(sims), 4),
            "n": n, "n_pairs": len(sims)}


# ─────────────────────────────────────────────────────────────
# 檢索正確性：對照黃金標準（golden chunk）
# ─────────────────────────────────────────────────────────────
def hit_at_k(hits: List[Dict[str, Any]], golden_doc_kw: str,
             golden_page: int) -> Dict[str, Any]:
    """
    黃金片段是否出現在 top-k？回 {hit, rank, k}。rank 從 1 起算，找不到為 None。
    golden_doc_kw：檔名關鍵字（如 '中心端'）；golden_page：頁碼。
    """
    for rank, h in enumerate(hits, 1):
        if golden_doc_kw in h.get("doc", "") and h.get("page") == golden_page:
            return {"hit": True, "rank": rank, "k": len(hits)}
    return {"hit": False, "rank": None, "k": len(hits)}


def retrieval_fingerprint(hits: List[Dict[str, Any]]) -> List[str]:
    """檢索結果指紋：doc+page+分數。用來驗『同查詢 N 次檢索是否完全一致』。"""
    return [f"{h['doc']}|p{h['page']}|{round(float(h['score']), 6)}" for h in hits]


def retrieval_stable(fingerprints: List[List[str]]) -> Dict[str, Any]:
    """多次檢索指紋是否全部相同。回 {stable, n_runs, distinct}。"""
    if not fingerprints:
        return {"stable": False, "n_runs": 0, "distinct": 0}
    distinct = len({tuple(fp) for fp in fingerprints})
    return {"stable": distinct == 1, "n_runs": len(fingerprints), "distinct": distinct}


# ─────────────────────────────────────────────────────────────
# 上下文稀釋：k 越大，黃金片段是否被擠到後面／擠出視窗
# ─────────────────────────────────────────────────────────────
def rank_of_golden(hits: List[Dict[str, Any]], golden_doc_kw: str,
                   golden_page: int) -> int:
    for rank, h in enumerate(hits, 1):
        if golden_doc_kw in h.get("doc", "") and h.get("page") == golden_page:
            return rank
    return 0  # 0 = 不在視窗內


def context_chars(hits: List[Dict[str, Any]]) -> int:
    """檢索進 prompt 的總字數（衡量是否可能超模型上下文）。"""
    return sum(len(h.get("text", "")) for h in hits)
