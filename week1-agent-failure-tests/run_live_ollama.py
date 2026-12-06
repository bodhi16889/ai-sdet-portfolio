#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週1 補充：接本機 Ollama 真跑一次 ReAct（端到端 smoke）
用途：證明「同一套控制流」餵真 LLM 也能跑，且能觀測它的失敗模式。
      注意：真 LLM 是非確定性的 → 這支是 smoke，不是回歸測試（回歸用 test_react_failures.py 的 stub）。
跑法： /usr/bin/python3 run_live_ollama.py
"""
import os
from openai import OpenAI
from react_agent import ReActAgent, LLMInterface, ToolExecutor

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("OLLAMA_MODEL", "ornith-1.5-64k:latest")


class OllamaLLM(LLMInterface):
    def __init__(self, model=MODEL, base=OLLAMA_BASE):
        # Ollama 的 OpenAI 相容端點：api_key 隨便填（本機不需驗證）
        self.client = OpenAI(api_key="ollama", base_url=base)
        self.model = model

    def think(self, messages, temperature=0):
        try:
            r = self.client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=temperature, stream=False,
            )
            return r.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001
            print(f"❌ Ollama 呼叫失敗: {e}")
            return None


def main():
    ex = ToolExecutor()
    # 免 key 的確定性工具
    def _add(s):
        # 容忍全形符號（LLM 常吐全形＋＝＊）與空白；失敗時回傳原文方便觀測
        raw = s
        s = (s.replace("＋", "+").replace("－", "-").replace("×", "*")
              .replace("＊", "*").replace("（", "(").replace("）", ")")
              .replace("＝", "=").replace(" ", "").strip())
        if s and all(c in "0123456789+-*/()." for c in s):
            try:
                return str(eval(s))
            except Exception as e:  # noqa: BLE001
                return f"算式錯誤({e})：原始輸入={raw!r}"
        return f"非法算式：原始輸入={raw!r}（清整後={s!r}）"

    ex.register("Add", "加法計算機，輸入如 '3+5' 回傳結果", _add)
    ex.register("Echo", "原樣回傳輸入字串", lambda s: s)

    llm = OllamaLLM()
    agent = ReActAgent(llm, ex, max_steps=4)
    q = "請用 Add 工具計算 12+30，再用 Echo 工具回傳 'done'，最後給我最終答案。"
    print(f"模型：{MODEL}\n問題：{q}\n" + "=" * 50)
    res = agent.run(q)
    print("=" * 50)
    print(f"結束原因：{res.stopped_reason}")
    print(f"步數：{res.steps}")
    print(f"最終答案：{res.final_answer}")
    print(f"observations：{res.observations}")
    print(f"errors：{res.errors}")
    print("\n提示：真 LLM 可能不照格式→ 正好觀察它落在哪種 stopped_reason（這就是非確定性）。")


if __name__ == "__main__":
    main()
