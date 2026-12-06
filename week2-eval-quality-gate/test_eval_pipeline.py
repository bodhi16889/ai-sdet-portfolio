#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週2：評估管線的單元測試（確定性，不依賴真 LLM）
====================================================
跑法： /usr/bin/python3 test_eval_pipeline.py   （純 stdlib）
驗證四塊：①工具匹配鬆散等價 ②Judge 解析 fail-safe ③WinRate 位置偏誤偵測 ④閘門邏輯
"""
from tool_call_eval import ToolCall, tool_call_match, evaluate_tool_calls, args_equivalent
from llm_judge import parse_judge_output, run_judge
from win_rate import parse_winner, run_win_rate
from quality_gate import check_gate, default_rules, GateRule

PASS, FAIL = 0, 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ✅ {name}")
    else:
        FAIL += 1; print(f"  ❌ {name}  {detail}")


def test_tool_match():
    print("\n[① 工具呼叫匹配]")
    # 完全一致
    r = tool_call_match(ToolCall("Add", {"a": 1, "b": 2}), ToolCall("Add", {"a": 1, "b": 2}))
    check("完全相同→對", r["match"], r)
    # 參數順序不同→對（dict 本來無序，但要驗 key 集合比對）
    r = tool_call_match(ToolCall("Add", {"b": 2, "a": 1}), ToolCall("Add", {"a": 1, "b": 2}))
    check("參數順序不同→對", r["match"], r)
    # 整數 vs 浮點→對
    r = tool_call_match(ToolCall("F", {"x": 2}), ToolCall("F", {"x": 2.0}))
    check("2 vs 2.0→對", r["match"], r)
    # 字串 vs 數字→對（"2" 與 2）
    r = tool_call_match(ToolCall("F", {"x": "2"}), ToolCall("F", {"x": 2}))
    check('"2" vs 2→對', r["match"], r)
    # 算式 expression→對（"12+30" 與 42）
    r = tool_call_match(ToolCall("F", {"x": "12+30"}), ToolCall("F", {"x": 42}))
    check('"12+30" vs 42→對', r["match"], r)
    # 工具名錯→錯
    r = tool_call_match(ToolCall("Sub", {"a": 1}), ToolCall("Add", {"a": 1}))
    check("工具名錯→錯", not r["match"], r)
    # 參數值錯→錯
    r = tool_call_match(ToolCall("Add", {"a": 1, "b": 3}), ToolCall("Add", {"a": 1, "b": 2}))
    check("參數值錯→錯", not r["match"], r)
    # 少參數→錯
    r = tool_call_match(ToolCall("Add", {"a": 1}), ToolCall("Add", {"a": 1, "b": 2}))
    check("缺參數→錯", not r["match"], r)
    # 沒有預測→錯
    r = tool_call_match(None, ToolCall("Add", {"a": 1}))
    check("無預測→錯", not r["match"], r)
    # 批次 + 分類
    res = evaluate_tool_calls(
        [ToolCall("Add", {"a": 1, "b": 2}), ToolCall("Echo", {"s": "hi"}), ToolCall("Add", {"a": 9, "b": 9})],
        [ToolCall("Add", {"a": 1, "b": 2}), ToolCall("Echo", {"s": "hi"}), ToolCall("Add", {"a": 1, "b": 2})],
    )
    check("批次總準確率 2/3", abs(res["overall_accuracy"] - 0.6667) < 1e-3, res["overall_accuracy"])
    check("分類 Add 正確 1/2", res["by_tool"]["Add"] == {"correct": 1, "total": 2, "acc": 0.5}, res["by_tool"]["Add"])
    check("分類 Echo 正確 1/1", res["by_tool"]["Echo"]["acc"] == 1.0, res["by_tool"]["Echo"])


def test_judge_parse():
    print("\n[② Judge 解析 fail-safe]")
    rubric = {"correctness": "c", "clarity": "l"}
    # 正常 JSON
    p = parse_judge_output('{"correctness": 4, "clarity": 5, "comments": "好"}', rubric)
    check("正常 JSON 解析", p["parsed"] and p["scores"]["correctness"] == 4.0, p)
    check("平均分=(4+5)/2=4.5", p["total"] == 4.5, p["total"])
    # markdown 圍籬
    p = parse_judge_output('```json\n{"correctness": 3, "clarity": 3}\n```', rubric)
    check("去 markdown 圍籬", p["parsed"] and p["total"] == 3.0, p)
    # 破損 JSON（多逗號）→ 抽數字降級
    p = parse_judge_output('{"correctness": 2, "clarity": 4,}', rubric)
    check("破損 JSON→抽數字降級", p["parsed"] is not None, p)
    # 完全沒有 JSON → fail-safe（不丟例外）
    p = parse_judge_output("我覺得還不錯", rubric)
    check("無 JSON→parsed=False 不崩", p["parsed"] is False, p)
    # None
    p = parse_judge_output(None, rubric)
    check("None→fail-safe", p["parsed"] is False, p)
    # 真值/型別錯（字串分數）
    p = parse_judge_output('{"correctness": "4", "clarity": 3}', rubric)
    check("字串分數被忽略(只取數字型別)", "correctness" not in p["scores"], p["scores"])


def test_judge_report_fail_rate():
    print("\n[② b] Judge 批次：解析失敗率統計")
    items = [
        {"question": "q1", "answer": "a1"},
        {"question": "q2", "answer": "a2"},
    ]
    outs = iter(['{"correctness": 5, "completeness": 5, "clarity": 5}', "爛輸出沒有JSON"])
    rep = run_judge(items, lambda prompt: next(outs))
    check("2 筆中 1 筆解析失敗→50%", abs(rep.parse_fail_rate - 0.5) < 1e-9, rep.parse_fail_rate)
    check("有平均分", bool(rep.avg_scores), rep.avg_scores)


def test_win_rate_bias():
    print("\n[③ WinRate 位置偏誤偵測]")
    # 情況1：裁判永遠選「前面」那個（純位置偏誤）→ 兩輪不一致 → 作廢
    def always_first(prompt):
        return '{"winner": "A", "reason": "前面較好"}'
    rep = run_win_rate([{"question": "q", "answer_a": "AAA", "answer_b": "BBB"}], always_first)
    check("永遠選前面→判位置偏誤作廢", rep.biased == 1, f"biased={rep.biased}, a_wins={rep.a_wins}")

    # 情況2：裁判永遠選「內容較長的」→ 兩輪都選長的 → 可信（內容確實 A 較長）
    def always_longer(prompt):
        # prompt 裡 A 位/ B 位內容會交換；這裡模擬「選字數多的那個」
        # 抓 [回答A] 與 [回答B] 後的內容長度
        import re as _re
        mA = _re.search(r"\[回答A\]：(.*?)\n\n\[回答B\]", prompt, _re.S)
        mB = _re.search(r"\[回答B\]：(.*?)\n\n", prompt, _re.S)
        la = len(mA.group(1)) if mA else 0
        lb = len(mB.group(1)) if mB else 0
        return '{"winner": "A"}' if la >= lb else '{"winner": "B"}'
    rep = run_win_rate([{"question": "q",
                         "answer_a": "很長很長的A回答內容比較詳細完整",
                         "answer_b": "短"}], always_longer)
    check("永遠選內容較長→兩輪一致→可信 A 勝", rep.a_wins == 1, f"a_wins={rep.a_wins}, biased={rep.biased}")

    # 情況3：兩輪都 Tie
    rep = run_win_rate([{"question": "q", "answer_a": "x", "answer_b": "y"}],
                       lambda p: '{"winner": "Tie"}')
    check("兩輪 Tie→ties=1", rep.ties == 1, f"ties={rep.ties}")

    # 情況4：解析失敗
    rep = run_win_rate([{"question": "q", "answer_a": "x", "answer_b": "y"}],
                       lambda p: "無法判斷")
    check("解析失敗→unparsed=1", rep.unparsed == 1, f"unparsed={rep.unparsed}")

    # parse_winner 單元
    check("parse 回答A→A", parse_winner('{"winner":"A"}')["winner"] == "A")
    check("parse 平手→Tie", parse_winner('{"winner":"平手"}')["winner"] == "Tie")
    check("parse 垃圾→None", parse_winner("???")["winner"] is None)


def test_gate():
    print("\n[④ 品質閘門邏輯]")
    # 全過
    m = {"tool_accuracy": 0.95, "tool_n": 30,
         "judge_correctness": 4.0, "judge_n": 20, "judge_parse_rate": 1.0, "win_rate": 0.6}
    rep = check_gate(m, default_rules())
    check("全達標→PASS", rep.overall == "PASS", rep.summary())

    # 工具準確率不足 → FAIL
    m["tool_accuracy"] = 0.80
    rep = check_gate(m, default_rules())
    check("工具準確率80%→FAIL", rep.overall == "FAIL", rep.overall)

    # 樣本不足 → INSUFFICIENT；且若「沒有硬門檻真正 PASS」→ 整體 INCONCLUSIVE（不能算 PASS）
    m2 = {"tool_accuracy": 0.99, "tool_n": 3,
          "judge_correctness": 5.0, "judge_n": 2, "judge_parse_rate": 1.0}
    rep = check_gate(m2, default_rules())
    statuses = [r["status"] for r in rep.results]
    check("樣本不足→出現 INSUFFICIENT", "INSUFFICIENT" in statuses, statuses)
    check("全是樣本不足→INCONCLUSIVE(不可宣稱PASS)", rep.overall == "INCONCLUSIVE", rep.overall)

    # 缺指標 → ERROR → FAIL
    rep = check_gate({}, default_rules())
    check("缺指標→ERROR→FAIL", rep.overall == "FAIL", rep.overall)

    # 軟門檻(win_rate)不過 → 只 WARN 不 FAIL
    m3 = {"tool_accuracy": 0.95, "tool_n": 30, "judge_correctness": 4.0,
          "judge_n": 20, "judge_parse_rate": 1.0, "win_rate": 0.30}
    rep = check_gate(m3, default_rules())
    winrec = [r for r in rep.results if r["rule"].startswith("無退化")][0]
    check("軟門檻 win_rate 30%→WARN 但仍 PASS", winrec["status"] == "WARN" and rep.overall == "PASS",
          f"{winrec['status']}, overall={rep.overall}")


if __name__ == "__main__":
    test_tool_match()
    test_judge_parse()
    test_judge_report_fail_rate()
    test_win_rate_bias()
    test_gate()
    print(f"\n===== 結果：{PASS} PASS / {FAIL} FAIL =====")
    import sys
    sys.exit(FAIL)
