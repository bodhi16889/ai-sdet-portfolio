# 週1 專案：ReAct 失敗模式測試套件

> AI-SDET 精讀路線 第 1 週動手作業（對應 hello-agents 第 4 章 ReAct 範式）
> 日期：2026-12-06 ｜ 全在本機實跑，不需 API key、不依賴網路

## 這在做什麼（一句話）

ReAct agent 的「控制流」把使用者問題→Thought→Action→Observation 迴圈→Finish。
這專案**把這個迴圈裡每一種會出錯的地方，變成確定性、可重複的測試案例**——
這正是 SDET 進到 AI 領域的第一課：**先能穩定地讓它「照預期地失敗」，才談得上測品質**。

## 核心方法論（重點，比程式重要）

| 測什麼 | 用什麼測 | 為什麼 |
|---|---|---|
| **控制流**（會不會爆、會不會卡、錯誤可否觀測）| **Stub LLM**（注入固定輸出）| 控制流邏輯是確定性的，用真 LLM 反而測不穩 |
| **品質**（答得好不好、工具選得對不對）| 真 LLM + 第12章評估（BFCL/LLM-Judge）| 品質本質非確定性，要統計，不是斷言 |

→ **兩者分開**。這套 `test_react_failures.py` 只做前者（控制流）。

## 檔案

| 檔 | 作用 |
|---|---|
| `react_agent.py` | 被測物：ReAct 控制流（複刻第4章，LLM 抽成可注入介面）＋改良解析器 `parse_first_action` |
| `test_react_failures.py` | 20 個斷言的失敗模式測試（純 stdlib，`/usr/bin/python3` 直接跑）|
| `run_live_ollama.py` | 端到端 smoke：接本機 Ollama（ornith-1.5-64k）真跑一次 |

## 跑法

```bash
cd ~/work/ai-sdet-week1
/usr/bin/python3 test_react_failures.py   # 期望 20 PASS / 0 FAIL, exit 0
/usr/bin/python3 run_live_ollama.py       # 接本機 Ollama 真跑（非確定性，看 stopped_reason）
```

## 已涵蓋的失敗模式（F1–F11）

- F1 正常 happy path（工具→Finish）
- F2 模型回空/None → 立即停、不崩
- F3 輸出缺 Action → unparseable
- F4 呼叫不存在的工具 → 回饋錯誤後能自我修正
- F5 工具執行丟例外 → agent 不崩、記錯誤
- F6 Action 格式非法（缺方括號）→ **修了一個「錯誤不可觀測」的缺陷**
- F7 無限迴圈 → `max_steps` 剎車
- F8 Finish 內含 `]` → 正則貪婪邊界
- F9 直接 Finish 不呼叫工具
- F10 工具名大小寫不符 → 契約敏感
- **F11 一段回應含多個 Action → 貪婪正則污染工具輸入（真 LLM 跑出來的真缺陷）**
- F11b 改良解析器只取第一個 Action → 對照證明能修

## 兩個真實發現（這次跑的價值所在）

1. **F6：錯誤「不可觀測」是缺陷**。原版把非法 Action 的錯誤只寫進 history、沒進可被斷言的 `errors`/`observations` → 測試抓出來，修成可觀測。

2. **F11：貪婪正則 vs 真 LLM 多段輸出**。書上 `Action:\s*(.*?)$`（DOTALL）遇到模型一次吐多段 Thought/Action 時，會**從第一個 Action 一路吃到文本結尾**，把後面段落全塞進工具輸入。真 LLM（ornith）實測就會這樣 → stub 測不到、只有 live 跑現形。已寫 `parse_first_action` 改良版並用 F11b 證明修好。
   - **教訓**：ReAct 解析器對真 LLM 的「格式不聽話」極脆弱；上生產前必須用真模型反覆試、把每種怪輸出固化成測試。

## 下一步（第 2 週預告）

控制流測完，換測「品質」：用第 12 章 BFCL 思路量「工具呼叫對不對」、LLM-Judge 量「答得好不好」、Win Rate 做 A/B 版本比較 → 形成真正的「Agent 回歸 + 品質閘門」（等於把 trading-gates 的閘門概念搬到 AI）。
