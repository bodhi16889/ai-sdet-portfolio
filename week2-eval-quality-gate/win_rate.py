#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2 模組 C：A/B 勝率（Win Rate）+ 位置偏誤偵測
==================================================
用途：比較兩個版本的 Agent（v1 vs v2 / modelA vs modelB），誰的回答更好。
做法（教材第12.4.5）：讓裁判看兩個回答，選赢家（A / B / Tie）。

SDET 關鍵點（比 Win Rate 數字更重要）：
  **位置偏誤（position bias）**：裁判常偏袒「排在前面的」或「比較長的」。
  正確做法：同一組回答，**交換順序各評一次**：
    - 第一輪 A在前、B在後；第二輪 B在前、A在後。
    - 若兩輪都選「實際同一個版本」→ 可信的勝。
    - 若第一輪選前者、第二輪選後者（都選位置不選內容）→ 該筆判為「偏誤、作廢」。
  這樣算出來的 win rate 才是可相信的（教材範例的 actual_order/actual_winner 就是在做這件事）。
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable


def build_compare_prompt(question: str, first: str, second: str,
                         first_label="回答A", second_label="回答B") -> str:
    return f"""你是嚴格的品質評審。請比較兩個回答，選出整體品質更好的那一個。
問題：{question}

[{first_label}]：{first}

[{second_label}]：{second}

評比依據：正確性、完整性、清楚度、對問題的貼合度。
請只輸出 JSON：{{"winner": "A" | "B" | "Tie", "reason": "<一句話>"}}
其中 A = {first_label}，B = {second_label}。只輸出 JSON。"""


def parse_winner(text: Optional[str]) -> Dict[str, Any]:
    """fail-safe 解析裁判的 winner。"""
    if not text:
        return {"winner": None, "reason": "裁判無回應", "parsed": False}
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            w = str(obj.get("winner", "")).strip()
            if w in ("A", "B", "Tie", "平手"):
                return {"winner": ("Tie" if w == "平手" else w),
                        "reason": str(obj.get("reason", ""))[:200], "parsed": True}
        except json.JSONDecodeError:
            pass
    # 降級：抓關鍵字
    low = cleaned.lower()
    if "tie" in low or "平手" in low:
        return {"winner": "Tie", "reason": cleaned[:100], "parsed": True}
    if re.search(r'\bwinner\b\W{0,10}[AB]\b', low):
        pass
    if "回答a" in low or '"a"' in low:
        return {"winner": "A", "reason": cleaned[:100], "parsed": True}
    if "回答b" in low or '"b"' in low:
        return {"winner": "B", "reason": cleaned[:100], "parsed": True}
    return {"winner": None, "reason": f"解析失敗：{cleaned[:80]}", "parsed": False}


@dataclass
class WinRateReport:
    total_pairs: int = 0
    a_wins: int = 0          # 實際 A(version_a) 勝
    b_wins: int = 0
    ties: int = 0
    biased: int = 0          # 位置偏誤作廢
    unparsed: int = 0
    a_win_rate: float = 0.0  # 只算「可信」的比較
    details: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self, name_a="A", name_b="B") -> str:
        valid = self.a_wins + self.b_wins + self.ties
        return (f"A/B 比較 {self.total_pairs} 組（可信 {valid}、位置偏誤作廢 {self.biased}、解析失敗 {self.unparsed}）\n"
                f"  {name_a} 勝 {self.a_wins}  |  {name_b} 勝 {self.b_wins}  |  平手 {self.ties}\n"
                f"  {name_a} 勝率（排除偏誤/失敗）= {self.a_win_rate:.1%}")


def run_win_rate(pairs: List[Dict[str, str]], llm_think: Callable[[str], Optional[str]],
                 name_a="A", name_b="B") -> WinRateReport:
    """
    pairs: [{"question":..,"answer_a":..,"answer_b":..}]
    對每組做「正序 + 反序」兩次評比，偵測位置偏誤。
    """
    rep = WinRateReport(total_pairs=len(pairs))
    for p in pairs:
        q, ans_a, ans_b = p["question"], p["answer_a"], p["answer_b"]

        # 正序：A在前
        r1 = parse_winner(llm_think(build_compare_prompt(q, ans_a, ans_b, "回答A", "回答B")))
        # 反序：B在前（標籤仍標明內容身分，避免混淆）
        r2 = parse_winner(llm_think(build_compare_prompt(q, ans_b, ans_a, "回答B", "回答A")))

        if not r1["parsed"] or not r2["parsed"]:
            rep.unparsed += 1
            rep.details.append({"q": q[:30], "verdict": "unparsed", "r1": r1, "r2": r2})
            continue

        # 把兩輪結果都映射到「實際版本」：A 版 / B 版
        def to_version(winner, order):
            # order="AB" 表示正序（A版在前）；"BA" 表示反序（B版在前）
            if winner == "Tie":
                return "Tie"
            if order == "AB":
                return "A" if winner == "A" else "B"
            else:  # BA：prompt 的 A 位其實是 B 版
                return "B" if winner == "A" else "A"

        v1 = to_version(r1["winner"], "AB")
        v2 = to_version(r2["winner"], "BA")

        if v1 == "Tie" and v2 == "Tie":
            rep.ties += 1
            rep.details.append({"q": q[:30], "verdict": "tie"})
        elif v1 == v2 and v1 in ("A", "B"):
            # 兩輪都選同一個「實際版本」→ 可信
            if v1 == "A":
                rep.a_wins += 1
            else:
                rep.b_wins += 1
            rep.details.append({"q": q[:30], "verdict": f"{v1}可信"})
        else:
            # 兩輪不一致（多半是位置偏誤：各選前面那個）→ 作廢
            rep.biased += 1
            rep.details.append({"q": q[:30], "verdict": "位置偏誤作廢",
                                "v1": v1, "v2": v2})

    valid = rep.a_wins + rep.b_wins + rep.ties
    rep.a_win_rate = round(rep.a_wins / valid, 4) if valid else 0.0
    return rep
