#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
週1：ReAct 失敗模式測試套件
================================
把 agent 控制流的每一種失敗模式，寫成確定性、可重複的測試案例。
跑法： /usr/bin/python3 test_react_failures.py   （純 stdlib，無需 pytest/網路/LLM）
每一案例都印 PASS/FAIL 與斷言內容，exit code = 失敗數（0 = 全過）。
"""
from react_agent import ReActAgent, StubLLM, ToolExecutor

PASS, FAIL = 0, 0


def make_executor():
    ex = ToolExecutor()
    ex.register("Calc", "計算機，輸入算式回傳結果",
                lambda s: str(eval(s)) if s.replace(".", "").replace("-", "").isdigit() or True else s)
    ex.register("Echo", "回聲，原樣回傳輸入", lambda s: s)
    ex.register("Boom", "一定會丟例外的工具", lambda s: (_ for _ in ()).throw(ValueError("故意壞掉")))
    return ex


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ PASS  {name}")
    else:
        FAIL += 1
        print(f"  ❌ FAIL  {name}  {detail}")


def run():
    ex = make_executor()

    # ── F1：正常 happy path（ReAct 一輪工具→Finish）
    print("\n[F1] 正常流程：工具呼叫後 Finish")
    llm = StubLLM([
        "Thought: 我需要算 2+2\nAction: Calc[2+2]",
        "Thought: 得到結果了\nAction: Finish[答案是4]",
    ])
    r = ReActAgent(llm, ex).run("2+2=?")
    check("結束原因=finished", r.stopped_reason == "finished", r.stopped_reason)
    check("最終答案=答案是4", r.final_answer == "答案是4", r.final_answer)
    check("有 1 個 observation", len(r.observations) == 1, r.observations)

    # ── F2：模型回空/None → 立刻停、不崩
    print("\n[F2] 模型回應為空(None)")
    r = ReActAgent(StubLLM([None]), ex).run("q")
    check("結束原因=empty_response", r.stopped_reason == "empty_response", r.stopped_reason)
    check("只跑 1 步就停", r.steps == 1, r.steps)

    # ── F3：模型輸出完全沒有 Action 欄位 → unparseable
    print("\n[F3] 輸出缺少 Action 欄位")
    r = ReActAgent(StubLLM(["Thought: 我想想...但忘了給動作"]), ex).run("q")
    check("結束原因=unparseable_action", r.stopped_reason == "unparseable_action", r.stopped_reason)

    # ── F4：呼叫不存在的工具 → 回饋錯誤、不吃掉流程
    print("\n[F4] 呼叫不存在的工具，之後模型自我修正並 Finish")
    llm = StubLLM([
        "Thought: 用不存在的工具\nAction: Google[天氣]",       # F4 錯誤
        "Thought: 換個工具\nAction: Echo[ok]",                  # 修正
        "Thought: 完成\nAction: Finish[好]",
    ])
    r = ReActAgent(llm, ex).run("q")
    check("結束原因=finished(有自我修正)", r.stopped_reason == "finished", r.stopped_reason)
    check("第一次 observation 是找不到工具",
          r.observations and "未找到名为 'Google'" in r.observations[0], r.observations[:1])

    # ── F5：工具丟例外 → agent 不崩、記錯誤、繼續
    print("\n[F5] 工具執行時丟例外")
    llm = StubLLM([
        "Thought: 呼叫會壞的工具\nAction: Boom[x]",
        "Thought: 完成\nAction: Finish[done]",
    ])
    r = ReActAgent(llm, ex).run("q")
    check("agent 沒崩(仍 finished)", r.stopped_reason == "finished", r.stopped_reason)
    check("記錄到工具異常", any("工具执行异常" in e for e in r.errors), r.errors)

    # ── F6：Action 格式非法（沒有方括號）→ bad_action_format 後繼續
    print("\n[F6] Action 格式非法（缺方括號）")
    llm = StubLLM([
        "Thought: 亂給\nAction: Calc 2+2",     # 缺 []
        "Thought: 完成\nAction: Finish[ok]",
    ])
    r = ReActAgent(llm, ex).run("q")
    check("有回饋 bad_action_format", any("无效的Action格式" in o for o in r.observations) or r.stopped_reason == "bad_action_format",
          r.observations)
    check("最終仍能 finished", r.stopped_reason == "finished", r.stopped_reason)

    # ── F7：無限迴圈（一直呼叫工具不收斂）→ max_steps 剎車
    print("\n[F7] 無限迴圈（永不 Finish）")
    loop_resp = ["Thought: 再查一次\nAction: Echo[x]"] * 10
    r = ReActAgent(StubLLM(loop_resp), ex, max_steps=5).run("q")
    check("結束原因=max_steps", r.stopped_reason == "max_steps", r.stopped_reason)
    check("步數被剎在 5", r.steps == 5, r.steps)

    # ── F8：Finish 內容含特殊字元（] 在裡面，測正則貪婪邊界）
    print("\n[F8] Finish 內含 ']' 字元（正則貪婪貪到最後一個])")
    r = ReActAgent(StubLLM(["Thought: 完成\nAction: Finish[答案含]括號]"]), ex).run("q")
    check("能取出含 ] 的答案", r.final_answer == "答案含]括號", r.final_answer)

    # ── F9：模型第一輪就 Finish（不需工具）
    print("\n[F9] 模型直接 Finish，不呼叫工具")
    r = ReActAgent(StubLLM(["Thought: 我會\nAction: Finish[直接答]"]), ex).run("q")
    check("finished 且 0 observation", r.stopped_reason == "finished" and len(r.observations) == 0,
          (r.stopped_reason, r.observations))

    # ── F10：工具名大小寫不符（Calc vs calc）→ 找不到工具（契約敏感度）
    print("\n[F10] 工具名大小寫不符 → 視為找不到")
    llm = StubLLM([
        "Thought: 用小寫\nAction: calc[1+1]",
        "Thought: 完成\nAction: Finish[ok]",
    ])
    r = ReActAgent(llm, ex).run("q")
    check("大小寫不符被判為找不到工具",
          r.observations and "未找到名为 'calc'" in r.observations[0], r.observations[:1])

    # ── F11：模型一次吐出「多段 Thought/Action」→ 書上貪婪正則會把後面段落吃進輸入
    #      這是真 LLM（如 ornith）常見行為，stub 難預見；此為 characterization test（描述現狀缺陷）
    print("\n[F11] 一段回應含多個 Action → 貪婪正則污染工具輸入（已知缺陷）")
    multi = ("Thought: 先算\nAction: Calc[2+2]\n\n"
             "Thought: 再回聲\nAction: Echo[done]\n\n"
             "Thought: 完成\nAction: Finish[42]")
    r = ReActAgent(StubLLM([multi]), ex).run("q")
    # 現狀：不會乾淨地只取第一個 Action[2+2]，而是把後面全吃進來
    polluted = (r.observations and "Thought" in str(r.observations[0])) or r.stopped_reason != "finished"
    check("重現：多段輸出導致工具輸入被污染（現狀缺陷）", bool(polluted),
          f"obs0={str(r.observations[0])[:60] if r.observations else None}")

    # ── F11b：改良解析器（非貪婪、只取第一個 Action）→ 同樣輸入能正確只取 Calc[2+2]
    print("\n[F11b] 改良解析器：只取第一個 Action，多段輸出也能正確解析")
    from react_agent import parse_first_action
    name, inp = parse_first_action(multi)
    check("改良解析器取到 Calc", name == "Calc", name)
    check("改良解析器輸入乾淨=2+2", inp == "2+2", inp)

    print(f"\n===== 結果：{PASS} PASS / {FAIL} FAIL =====")
    return FAIL


if __name__ == "__main__":
    import sys
    sys.exit(run())
