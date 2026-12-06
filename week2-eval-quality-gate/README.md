# 週2 專案：Agent 評估管線 + AI 品質閘門

> AI-SDET 精讀路線 第 2 週動手作業（對應 hello-agents 第 12 章：智能體性能評估）
> 日期：2026-12-06 ｜ 自建純 stdlib 版（不依賴 hello_agents 套件）｜ 本機 Ollama 實跑

## 這在做什麼（一句話）

第 1 週測「控制流會不會爆」；第 2 週測「**品質好不好、有沒有退化**」。
把三種評估串成一條管線，最後過「品質閘門」——**這就是把你 trading-gates 的閘門概念搬到 AI**。

```
被測 Agent ──┬─→ ①工具呼叫準確率（BFCL 式鬆散等價比對）
             ├─→ ②LLM-Judge 主觀評分（多維 rubric）
             ├─→ ③A/B Win Rate（含位置偏誤偵測）
             └─→ ④品質閘門（門檻 ratchet，任一硬門檻不過＝FAIL）
```

## 檔案

| 檔 | 作用 |
|---|---|
| `tool_call_eval.py` | ①工具呼叫評估：結構化 ToolCall + 鬆散等價（順序/型別/算式）比對 |
| `llm_judge.py` | ②LLM-as-Judge：rubric 打分 + **fail-safe JSON 解析** |
| `win_rate.py` | ③A/B 勝率 + **位置偏誤偵測**（正序/反序各評一次） |
| `quality_gate.py` | ④品質閘門：硬/軟門檻、樣本量保護、**INCONCLUSIVE 語義** |
| `test_eval_pipeline.py` | 34 個確定性斷言（stub 注入，不依賴真 LLM）|
| `run_eval_e2e.py` | 端到端：接本機 Ollama 真跑，產 md+json 報告 |

## 跑法

```bash
cd ~/work/ai-sdet-week2
/usr/bin/python3 test_eval_pipeline.py   # 期望 34 PASS / 0 FAIL, exit 0
/usr/bin/python3 run_eval_e2e.py         # 接 Ollama 真跑，產 reports/eval_report_*.md
```

## 四個「SDET 眉角」（教材沒強調、但這才是你的價值）

### 1. 鬆散等價比對，不是字串相等
BFCL 的洞見：LLM 輸出自由，`2`、`2.0`、`"2"`、`"12+30"`（算出42）都該視為同一個值；參數順序不同也該算對。`tool_call_eval._normalize_value` 做這件事。

### 2. Judge 的輸出也要 fail-safe
裁判（LLM）回的是自由文字，可能包 markdown、可能 JSON 破損。`parse_judge_output` 三層降級：正常 JSON → 去圍籬 → 抽數字 → 判 `parsed=False`，**永不丟例外**。並統計「解析失敗率」——它本身就是一個品質指標。

### 3. Win Rate 必須測「位置偏誤」
裁判常偏袒「排前面的」或「比較長的」。`run_win_rate` 對每組**正序＋反序各評一次**：兩輪都選同一個「實際版本」才可信；一輪選前者、一輪選後者＝位置偏誤，該筆作廢。**這樣算出的勝率才不會被裁判的偏心污染。**

### 4. 樣本不足 ≠ 通過（本次最重要的發現）
第一版 e2e 跑出來：三個硬門檻全是 `INSUFFICIENT`（樣本 8 < 要求 20），但閘門卻報 `PASS` ——**等於「什麼都沒驗到卻說通過」**。這是 AI 評估最危險的假信心陷阱。已修為：沒有任一硬門檻「真正驗過且過」→ 整體 `INCONCLUSIVE`（exit 2），**不可當作通過**。

## 本次實跑結果（本機 ornith-1.5-64k）

- 工具準確率：**6/8 = 75%**
- 兩個 ❌ 是**真發現**：模型輸出 `target:'ja'`／`'English'`，我人工期望寫 `'日文'`／`'英文'`。**語意相同、且模型的 `ja` 其實更符合 API 規格** → 這不是模型錯，是**我的 golden set 標錯了**。
  → **AI 評估最陰險的坑：你的標準答案本身可能是錯的。** 每次評估失敗，先懷疑 golden set。
- Judge 評分 5/5/5、解析失敗率 0%
- A/B：v2 條列式勝 v1 直答（2:0，無位置偏誤）
- 閘門：`INCONCLUSIVE`（樣本量未達門檻，正確地不宣稱通過）

## 三個被測試抓出並修掉的缺陷
1. （第1週 F6）錯誤不可觀測
2. （第2週）軟門檻缺指標被判 ERROR→FAIL（軟門檻不該有能力擋下整體）
3. （第2週）樣本不足卻報 PASS → 改 INCONCLUSIVE

## 下一步（第 3 週預告）

非確定性的來源：第 8 章記憶/RAG + 第 9 章上下文工程。用你的 icash-rag 做「同一問題問 5 次的答案變異度基線」，把「檢索到錯片段」「上下文溢出」變成新的缺陷類別。
