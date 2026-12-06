#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2 模組 A：工具呼叫準確率評估（BFCL 式）
==============================================
核心問題：Agent 面對問題時，「選的工具對不對、參數對不對」。
BFCL 的洞見：LLM 輸出是自由的，不能用字串相等比對；要「結構化 + 鬆散等價」比對：
  - 參數順序不同 → 應算對
  - 等價表達式（2+2 vs 4、'abc' vs "abc"、整數2 vs 2.0）→ 應算對
  - 工具名錯、參數值錯 → 算錯

本模組只做「比對器」本身（確定性、可單元測試），不呼叫 LLM。
被測的 agent 產出 `ToolCall(name, args)`，這裡判它對不對。
"""
import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    """一次工具呼叫的結構化表示。args 是 dict。"""
    name: str
    args: Dict[str, Any] = field(default_factory=dict)

    def as_tuple(self):
        return (self.name, self.args)


# ─────────────────────────────────────────────────────────────
# 數值/字串等價：讓 2、2.0、"2" 視為同一個值；"abc" 與 'abc' 相同
# ─────────────────────────────────────────────────────────────
def _normalize_value(v: Any) -> Any:
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    if isinstance(v, str):
        s = v.strip()
        # 嘗試把 "12+30" 這種純算式求值（BFCL 對 expression 型參數的寬容）
        if re.fullmatch(r"[0-9+\-*/(). ]+", s):
            try:
                return ("num", float(eval(s, {"__builtins__": {}}, {})))
            except Exception:  # noqa: BLE001
                pass
        return ("str", s)
    if isinstance(v, list):
        return ("list", tuple(_normalize_value(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted((k, _normalize_value(val)) for k, val in v.items())))
    return ("other", repr(v))


def args_equivalent(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """兩組參數是否等價（key 集合相同、每個值等價）。"""
    if set(a.keys()) != set(b.keys()):
        return False
    return all(_normalize_value(a[k]) == _normalize_value(b[k]) for k in a)


def tool_call_match(predicted: Optional[ToolCall], expected: ToolCall) -> Dict[str, Any]:
    """回 {match: bool, reason: str}。分三層：工具名→參數 key→參數值。"""
    if predicted is None:
        return {"match": False, "reason": "沒有產生任何工具呼叫"}
    if predicted.name != expected.name:
        return {"match": False,
                "reason": f"工具名不符: 預測 '{predicted.name}' vs 期望 '{expected.name}'"}
    if set(predicted.args.keys()) != set(expected.args.keys()):
        return {"match": False,
                "reason": f"參數鍵不符: 預測 {sorted(predicted.args)} vs 期望 {sorted(expected.args)}"}
    if not args_equivalent(predicted.args, expected.args):
        return {"match": False,
                "reason": f"參數值不符: 預測 {predicted.args} vs 期望 {expected.args}"}
    return {"match": True, "reason": "OK"}


def evaluate_tool_calls(predictions: List[Optional[ToolCall]],
                        expected: List[ToolCall]) -> Dict[str, Any]:
    """批次評估。回總準確率 + 分類 + 逐筆明細（BFCL 慣例：分類準確率比總分更有診斷力）。"""
    assert len(predictions) == len(expected), "預測與期望筆數需一致"
    details = []
    correct = 0
    # 分類：依 expected 的 tool 名分組（可換成自己業務的分類維度）
    by_cat: Dict[str, List[int]] = {}
    for i, (p, e) in enumerate(zip(predictions, expected)):
        r = tool_call_match(p, e)
        ok = int(r["match"])
        correct += ok
        by_cat.setdefault(e.name, [0, 0])
        by_cat[e.name][0] += ok
        by_cat[e.name][1] += 1
        details.append({"idx": i, "expected": e.as_tuple(),
                        "predicted": p.as_tuple() if p else None,
                        "success": r["match"], "reason": r["reason"]})
    cat_acc = {k: {"correct": v[0], "total": v[1],
                   "acc": round(v[0] / v[1], 4) if v[1] else None}
               for k, v in by_cat.items()}
    total = len(expected)
    return {
        "total": total,
        "correct": correct,
        "overall_accuracy": round(correct / total, 4) if total else None,
        "by_tool": cat_acc,
        "details": details,
    }
