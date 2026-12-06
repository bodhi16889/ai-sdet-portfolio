#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週1 專案：ReAct 失敗模式測試套件（AI-SDET 入門）
================================================
目的：驗證「ReAct agent 的控制流」在各種壞輸入下，行為是否可預期。
手法（SDET 正解）：用「可注入的 Stub LLM」餵入事先寫好的模型輸出，
     讓控制流的每一種失敗模式都變成 **確定性、可重複** 的測試，
     不受真 LLM 隨機性干擾。真 LLM 的「品質」另外用第12章評估（BFCL/LLM-Judge）量。

不依賴網路、不依賴真 LLM、不需任何 API key。
被測物（agent 核心）複刻自 hello-agents 第4章 ReAct.py，僅把 LLM 抽象成可注入介面。
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Callable, Dict, Any


# ─────────────────────────────────────────────────────────────
# 被測物：ReAct 控制流（與第4章 ReAct.py 同構，LLM 抽成介面）
# ─────────────────────────────────────────────────────────────
class LLMInterface:
    """LLM 介面。真實實作打 OpenAI 相容 API；測試用 Stub 注入固定輸出。"""
    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> Optional[str]:
        raise NotImplementedError


class StubLLM(LLMInterface):
    """測試替身：依序吐回預設好的字串（模擬模型在每一輪的回應）。"""
    def __init__(self, responses: List[Optional[str]]):
        self._responses = list(responses)
        self.calls = 0
        self.last_prompt = None

    def think(self, messages, temperature=0):
        self.calls += 1
        self.last_prompt = messages
        if not self._responses:
            return None  # 沒彈藥了 → 模擬模型無回應
        return self._responses.pop(0)


@dataclass
class ToolExecutor:
    """工具執行器（與第4章 tools.py 同構）。"""
    tools: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def register(self, name: str, description: str, func: Callable):
        self.tools[name] = {"description": description, "func": func}

    def get(self, name: str) -> Optional[Callable]:
        return self.tools.get(name, {}).get("func")

    def describe(self) -> str:
        return "\n".join(f"- {n}: {i['description']}" for n, i in self.tools.items())


@dataclass
class RunResult:
    """把 agent 一次 run 的結果結構化（可被測試斷言）。"""
    final_answer: Optional[str] = None
    stopped_reason: str = ""          # finished / max_steps / empty_response / unparseable_action / ...
    steps: int = 0
    observations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


REACT_PROMPT = """你是一个能调用外部工具的智能助手。
可用工具：
{tools}
请严格按格式回应：
Thought: 思考过程
Action: 行动，格式为 `工具名[输入]` 或 `Finish[最终答案]`
Question: {question}
History: {history}
"""


class ReActAgent:
    def __init__(self, llm: LLMInterface, executor: ToolExecutor, max_steps: int = 5):
        self.llm = llm
        self.executor = executor
        self.max_steps = max_steps

    def run(self, question: str) -> RunResult:
        res = RunResult()
        history: List[str] = []
        for step in range(1, self.max_steps + 1):
            res.steps = step
            prompt = REACT_PROMPT.format(
                tools=self.executor.describe(), question=question,
                history="\n".join(history),
            )
            text = self.llm.think([{"role": "user", "content": prompt}])

            # 失敗模式 A：模型回空/None
            if not text:
                res.stopped_reason = "empty_response"
                res.errors.append("LLM 未返回有效响应")
                return res

            thought, action = self._parse_output(text)
            # 失敗模式 B：解析不出 Action
            if not action:
                res.stopped_reason = "unparseable_action"
                res.errors.append(f"无法从输出解析 Action: {text!r}")
                return res

            if action.startswith("Finish"):
                res.final_answer = self._parse_action_input(action)
                res.stopped_reason = "finished"
                return res

            tool_name, tool_input = self._parse_action(action)
            # 失敗模式 C：Action 格式非法（不是 name[input]）
            if not tool_name:
                res.stopped_reason = "bad_action_format"
                err = f"无效的 Action 格式: {action!r}"
                res.errors.append(err)          # ← 修：記進可觀測的 errors（原本只進 history）
                res.observations.append("Observation: 无效的Action格式，请检查。")
                # 第4章是 continue（回饋 Observation 後繼續），這裡保持一致：
                history.append("Observation: 无效的Action格式，请检查。")
                continue

            fn = self.executor.get(tool_name)
            # 失敗模式 D：呼叫不存在的工具
            if fn is None:
                obs = f"错误：未找到名为 '{tool_name}' 的工具。"
                res.observations.append(obs)
                history.append(f"Action: {action}")
                history.append(f"Observation: {obs}")
                continue

            # 失敗模式 E：工具執行時丟例外（防 agent 崩潰）
            try:
                obs = fn(tool_input)
            except Exception as e:  # noqa: BLE001
                obs = f"工具执行异常: {type(e).__name__}: {e}"
                res.errors.append(obs)
            res.observations.append(str(obs))
            history.append(f"Action: {action}")
            history.append(f"Observation: {obs}")

        # 失敗模式 F：跑到 max_steps 還沒 Finish（無限迴圈 / 無法收斂）
        res.stopped_reason = "max_steps"
        return res

    # ---- 解析（與第4章同構；刻意保留其正則，方便測它的邊界）----
    @staticmethod
    def _parse_output(text: str):
        thought = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        action = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        return (thought.group(1).strip() if thought else None,
                action.group(1).strip() if action else None)

    @staticmethod
    def _parse_action(action_text: str):
        m = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        return (m.group(1), m.group(2)) if m else (None, None)

    @staticmethod
    def _parse_action_input(action_text: str):
        m = re.match(r"\w+\[(.*)\]", action_text, re.DOTALL)
        return m.group(1) if m else ""


# ─────────────────────────────────────────────────────────────
# 改良解析器（給 F11b 對照用）：只取「第一個」Action，避免貪婪把後面段落吃進輸入
# 書上原版用 re.match(r"Action:\s*(.*?)$", DOTALL) 會一路吃到文本結尾 → 多段輸出即污染。
# 改良：Action 只取到行尾（不跨空行）；工具輸入用非貪婪且遇「]」或換行即止。
# ─────────────────────────────────────────────────────────────
def parse_first_action(text: str):
    """回 (tool_name, tool_input)，只認第一個 Action 行的 name[input]。"""
    m = re.search(r"Action:\s*([A-Za-z_]\w*)\[([^\]\n]*)\]", text)
    return (m.group(1), m.group(2)) if m else (None, None)
