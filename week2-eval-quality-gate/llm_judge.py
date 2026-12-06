#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2 模組 B：LLM-as-Judge 主觀品質評分
========================================
當「對錯」不是二元（回答好不好、清不清楚、完不完整），就得用 LLM 當裁判打分。
教材第12.4.4 的做法：給裁判一份 rubric（評分規準），要它回 JSON 分數 + 理由。

SDET 關鍵點（教材沒強調、但你要在意）：
  1. 裁判輸出也是非確定性 → 解析失敗要「fail-safe」（不能讓整批評估因一筆 JSON 壞掉而崩）
  2. 裁判可能偏袒（position bias / verbosity bias）→ 所以後面 Win Rate 要做「交換順序」測偏誤
  3. 裁判本身也要校準：用已知答案的人工標註做一致性檢查

本模組：提供 judge() 介面 + strict JSON 解析 + 解析失敗的降級處理。
judge 的 LLM 可注入（測試用 stub、實跑用 Ollama）。
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# 評分維度（可依業務改；金融客服場景建議：正確性/合規性/完整度/語氣）
DEFAULT_RUBRIC = {
    "correctness": "答案是否事實正確、無幻覺（1-5）",
    "completeness": "是否完整回答了問題的所有要點（1-5）",
    "clarity": "表達是否清楚、無歧義（1-5）",
}


def build_judge_prompt(question: str, answer: str, rubric: Dict[str, str],
                       reference: Optional[str] = None) -> str:
    dims = "\n".join(f'  "{k}": <1-5 整數>,  // {v}' for k, v in rubric.items())
    ref = f"\n參考答案（若有）：{reference}\n" if reference else ""
    return f"""你是嚴格的品質評審。請依下列規準為「回答」打分（1=很差，5=很好）。
問題：{question}
{ref}
回答：{answer}

請只輸出一個 JSON 物件，格式：
{{
{dims}
  "comments": "<一句話理由>"
}}
只輸出 JSON，不要其他文字。"""


def parse_judge_output(text: Optional[str], rubric: Dict[str, str]) -> Dict[str, Any]:
    """從裁判的原始輸出抽出 JSON。fail-safe：抽不到就回 parsed=False，絕不丟例外。"""
    if not text:
        return {"parsed": False, "scores": {}, "total": None, "comments": "裁判無回應"}
    # 去掉 ```json ... ``` 圍籬（教材的裁判輸出常包 markdown）
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return {"parsed": False, "scores": {}, "total": None, "comments": f"無 JSON：{text[:80]}"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        # 二次嘗試：抓數字欄位（裁判偶爾多寫逗號/註解）
        nums = {k: float(re.search(rf'"{k}"\s*:\s*([0-9.]+)', cleaned).group(1))
                for k in rubric if re.search(rf'"{k}"\s*:\s*([0-9.]+)', cleaned)}
        if nums:
            return {"parsed": True, "scores": nums,
                    "total": round(sum(nums.values()) / len(nums), 3),
                    "comments": "（JSON 破損，已抽數字）+ " + cleaned[:60]}
        return {"parsed": False, "scores": {}, "total": None, "comments": f"JSON 解析失敗：{text[:80]}"}

    scores = {k: float(obj[k]) for k in rubric if k in obj and isinstance(obj.get(k), (int, float))}
    total = round(sum(scores.values()) / len(scores), 3) if scores else None
    return {"parsed": True, "scores": scores, "total": total,
            "comments": str(obj.get("comments", ""))[:200]}


@dataclass
class JudgeReport:
    results: List[Dict[str, Any]] = field(default_factory=list)
    parse_fail_rate: float = 0.0
    avg_scores: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"裁判評估 {len(self.results)} 筆；解析失敗率 {self.parse_fail_rate:.1%}"]
        for k, v in self.avg_scores.items():
            lines.append(f"  {k}: {v:.2f}")
        return "\n".join(lines)


def run_judge(items: List[Dict[str, str]], llm_think, rubric=None,
              reference_key: str = "reference") -> JudgeReport:
    """
    items: [{"question":..,"answer":..,"reference":..?}]
    llm_think: 函式 (prompt)->str，注入 stub 或 Ollama
    """
    rubric = rubric or DEFAULT_RUBRIC
    rep = JudgeReport()
    fails = 0
    score_buckets: Dict[str, List[float]] = {k: [] for k in rubric}
    for it in items:
        prompt = build_judge_prompt(it["question"], it["answer"], rubric,
                                    it.get(reference_key))
        raw = llm_think(prompt)
        parsed = parse_judge_output(raw, rubric)
        if not parsed["parsed"]:
            fails += 1
        for k, v in parsed["scores"].items():
            score_buckets[k].append(v)
        rep.results.append({**it, **parsed})
    rep.parse_fail_rate = fails / len(items) if items else 0.0
    rep.avg_scores = {k: round(sum(v) / len(v), 3) for k, v in score_buckets.items() if v}
    return rep
