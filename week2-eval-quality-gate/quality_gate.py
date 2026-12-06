#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2 模組 D：AI 品質閘門（Quality Gate）
==========================================
把你 trading-gates 的「閘門」概念搬到 AI：每個評估維度設門檻，任一不過 → 整體 FAIL。
CI 用法：evaluate 後呼叫 QualityGate.check()，exit code != 0 就擋住上線。

閘門設計原則（SDET 老規矩，搬到 AI 一樣成立）：
  - 門檻要「有依據」，不能拍腦袋 → 首次用 baseline 量測值設，之後只准升不准降（ratchet）
  - 分「硬門檻（gate）」和「軟指標（report only）」：安全/合規類是硬門檻
  - 樣本太少（< N）不判合格，只警告 → 避免用 3 筆就宣稱 100%
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GateRule:
    name: str
    metric: str           # 取自 metrics dict 的鍵
    op: str               # ">=", "<=", "=="
    threshold: float
    hard: bool = True     # True=硬門檻(不過即FAIL) / False=僅報告
    min_samples: int = 0  # 樣本數不足則此規則不判合格
    samples_key: Optional[str] = None  # metrics 裡代表樣本數的鍵

    def evaluate(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        val = metrics.get(self.metric)
        if val is None:
            # 缺指標：硬門檻→ERROR（擋下）；軟門檻→SKIP（不影響整體判定）
            return {"rule": self.name,
                    "status": "ERROR" if self.hard else "SKIP",
                    "detail": f"缺少指標 {self.metric}"}
        n = metrics.get(self.samples_key) if self.samples_key else None
        if self.min_samples and (n is None or n < self.min_samples):
            return {"rule": self.name, "status": "INSUFFICIENT",
                    "detail": f"樣本數 {n} < 要求 {self.min_samples}",
                    "value": val, "threshold": self.threshold}
        ok = {" >= ": val >= self.threshold, " <= ": val <= self.threshold,
              " == ": val == self.threshold}[" %s " % self.op]
        status = "PASS" if ok else ("FAIL" if self.hard else "WARN")
        return {"rule": self.name, "status": status, "value": val,
                "threshold": self.threshold, "op": self.op, "hard": self.hard,
                "detail": f"{self.metric}={val} {self.op} {self.threshold} → {'OK' if ok else 'NG'}"}


@dataclass
class GateReport:
    results: List[Dict[str, Any]] = field(default_factory=list)
    overall: str = "PASS"   # PASS / FAIL

    def summary(self) -> str:
        lines = [f"品質閘門結果：{self.overall}"]
        icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "ERROR": "💥", "INSUFFICIENT": "❔", "SKIP": "⏭️"}
        for r in self.results:
            lines.append(f"  {icon.get(r['status'],'?')} [{r['status']:12}] {r['rule']}: {r['detail']}")
        return "\n".join(lines)


def check_gate(metrics: Dict[str, Any], rules: List[GateRule]) -> GateReport:
    rep = GateReport()
    for rule in rules:
        rep.results.append(rule.evaluate(metrics))
    hard = [r for r in rep.results if r.get("hard", True)]
    # 任一硬門檻 FAIL/ERROR → FAIL
    if any(r["status"] in ("FAIL", "ERROR") for r in hard):
        rep.overall = "FAIL"
    # 沒有任何硬門檻「真正驗過且過」（全 INSUFFICIENT/SKIP）→ 不能算 PASS，判 INCONCLUSIVE
    elif not any(r["status"] == "PASS" for r in hard):
        rep.overall = "INCONCLUSIVE"
    else:
        rep.overall = "PASS"
    return rep


# ── 預設規則集（金融客服/工具型 Agent 的合理起點；門檻請用你自己的 baseline 校準）──
def default_rules() -> List[GateRule]:
    return [
        GateRule("工具呼叫準確率", "tool_accuracy", ">=", 0.90, hard=True,
                 min_samples=20, samples_key="tool_n"),
        GateRule("裁判平均分（正確性）", "judge_correctness", ">=", 3.5, hard=True,
                 min_samples=10, samples_key="judge_n"),
        GateRule("裁判解析成功率", "judge_parse_rate", ">=", 0.95, hard=True,
                 min_samples=10, samples_key="judge_n"),
        GateRule("無退化（勝率不低於 baseline）", "win_rate", ">=", 0.50, hard=False),
    ]
