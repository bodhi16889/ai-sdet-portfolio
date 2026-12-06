# AI-SDET Portfolio｜非確定性 AI 系統的品質工程

> 給 LLM/Agent 這種**非確定性系統**設計評估體系與品質閘門的實作集。
> 三個專案、75 個單元測試、全部本機可重跑、零外部 API key（週3 端到端可接本機 Ollama）。

我做了 18 年金融支付 SDET，轉向 AI Quality Architect。核心體悟：
**LLM/Agent 不能只靠「斷言對錯」測，要能同時量「控制流穩不穩」與「品質好不好」，並在兩者之間建立可擋關的閘門。**
這三個專案把這件事做成可執行的程式碼。

---

## 三個專案

| 專案 | 主題 | 測試 | 對應知識點 |
|---|---|---|---|
| [week1-agent-failure-tests](week1-agent-failure-tests/) | Agent 失敗模式測試（控制流）| 20 | ReAct 範式、Stub LLM 確定性測試 |
| [week2-eval-quality-gate](week2-eval-quality-gate/) | 評估管線 + 品質閘門（品質）| 34 | BFCL 工具評估、LLM-as-Judge、A/B 勝率、三態閘門 |
| [week3-rag-variance](week3-rag-variance/) | RAG 非確定性基線（真實專案）| 21 | 檢索/生成分離量測、hit@k、位置偏誤 |

---

## 核心方法論

### 1. 控制流 vs 品質，分開測
| 測什麼 | 手法 | 為什麼 |
|---|---|---|
| 控制流（會不會爆、會不會卡、錯誤可否觀測）| **Stub LLM**（注入固定輸出）| 控制流是確定性的，用真 LLM 反而測不穩 |
| 品質（答得好不好、工具選得對不對）| 真 LLM + 統計式評估 | 品質本質非確定性，要統計，不是斷言 |

### 2. 評估失敗先懷疑 golden set
模型輸出 `target:'ja'`、人工期望寫 `'日文'` —— 語意相同且模型的 `ja` 更符合 API 規格：**是標準答案標錯，不是模型錯**。

### 3. 樣本不足 ≠ 通過
AI 評估最危險的假信心陷阱。三態輸出 **PASS / FAIL / INCONCLUSIVE**：沒有任一硬門檻「真正驗過且過」→ 判 INCONCLUSIVE，不可當 PASS。

### 4. RAG 檢索與生成分開量
檢索（確定性）用「可重現性 + hit@k」量，生成（非確定性）用「N 次答案相似度」量。
實測：檢索 100% 可重現、hit@6 全中；生成 temp 0→0.7 相似度 1.0→0.645 → **非確定性源自生成，不是檢索**。

### 5. 測非確定性時，不能固定 seed
否則人為消滅變異，實驗失效。temp=0 給固定 seed（可重現基線）、temp>0 不給 seed（暴露真實變異）。

---

## 跑法

```bash
# 週1（純 stdlib，無依賴）
cd week1-agent-failure-tests && /usr/bin/python3 test_react_failures.py   # 20 PASS

# 週2（純 stdlib，無依賴）
cd week2-eval-quality-gate && /usr/bin/python3 test_eval_pipeline.py      # 34 PASS

# 週3（純函式測試，無依賴）
cd week3-rag-variance && /usr/bin/python3 test_rag_variance.py            # 21 PASS

# 週3 端到端（需本機 Ollama + icash-rag，local-only）
env -u PYTHONPATH RAG_EMBED_PROVIDER=ollama /usr/bin/python3 run_rag_baseline.py
```

CI 會自動跑前三個純測試套件（共 75 個斷言）。

---

## 這套在解什麼問題

傳統 QA 測「輸入→輸出是否等於期望值」。但 AI 系統：
- **非確定性**：同輸入不同輸出 → 不能只靠斷言
- **多層失效**：模型錯、工具錯、檢索錯、上下文溢出 → 要能定位是哪一層
- **品質主觀**：答得好不好沒有唯一答案 → 要 LLM-Judge + 位置偏誤校正

這三個專案就是我對這三點的可執行答案。

---

## 定位

> 我不是「用 AI 寫測試」的 QA，我是**給 LLM/Agent 這種非確定性系統設計評估體系與品質閘門**的 AI-Quality 工程師。

---

MIT License
