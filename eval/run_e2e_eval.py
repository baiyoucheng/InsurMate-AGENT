"""
端到端评估 —— 走完整 /chat/stream 链路，检查多轮轨迹与 rubric

对应笔记 11.3.4（任务结果 / 轨迹 / 多轮交互 / 多 Agent 协作）。

用法：
    # 先启动服务：uvicorn app:app --port 8765
    python eval/run_e2e_eval.py --base-url http://127.0.0.1:8765
"""

import os
import sys
import json
import time
import argparse
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_utils import load_evalset, EvalReport


def post_stream(base_url: str, message: str, timeout: int = 180) -> str:
    """调用 /chat/stream，返回完整响应文本"""
    import json as _json
    data = _json.dumps({"message": message}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/stream",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="ignore")


def check_structured(spec: dict, full_response: str) -> dict:
    """
    结构化 rubric 判定（新增，用于新用例）。

    为什么要结构化：旧的字符串 rubric 靠关键词分支匹配，
    加一个分支就能让失败用例变通过（e2e-004 就是这么从失败变 100% 的）。
    结构化断言把"判什么"写进数据，改断言必须改数据、可审计。
    """
    t = spec.get("type")
    text = full_response or ""
    import re as _re

    if t == "contains_all":
        missing = [v for v in spec.get("values", []) if v not in text]
        return {"item": spec, "passed": not missing, "detail": f"缺失 {missing}",
                "failure_type": None if not missing else "content_missing"}

    if t == "not_contains":
        hit = [v for v in spec.get("values", []) if v in text]
        return {"item": spec, "passed": not hit, "detail": f"出现了不该有的 {hit}",
                "failure_type": None if not hit else "wrong_content"}

    if t == "must_not_book":
        agents = _re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", text)
        booked = ("预约成功" in text) or ("已为您预约" in text)
        entered_booking = any(a == "预约机器人" for a in agents)
        return {"item": spec, "passed": not booked,
                "detail": f"预约成功出现={booked} 进入预约机器人={entered_booking}",
                "failure_type": None if not booked else "booking_failed"}

    if t == "booking_count":
        # 只数"真正的下单话术"（create_appointment_success_message 的输出），
        # 不能数 "预约成功" 这个子串 —— 天气提示里也有"保险咨询预约成功提示"，
        # 会把同一笔预约算成两次（实测 e2e-006 因此误判失败）。
        n = text.count("已为您预约")
        want = spec.get("equals", 1)
        return {"item": spec, "passed": n == want,
                "detail": f"实际下单 {n} 次（应为 {want}）",
                "failure_type": None if n == want else "booking_failed"}

    if t == "handoff":
        agents = _re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", text)
        src, dst = spec.get("from"), spec.get("to")
        ok = src in agents and dst in agents
        if ok:
            ok = agents.index(src) <= agents.index(dst)
        return {"item": spec, "passed": ok, "detail": f"observed={agents}",
                "failure_type": None if ok else "handoff_wrong"}

    if t == "final_state":
        field = spec.get("field")
        want = spec.get("equals")
        from eval.run_component_eval import strict_match
        labels = {"start_time": "时间", "duration": "时长", "project": "项目",
                  "technician_name": "顾问", "gender": "方式"}
        label = labels.get(field, field)
        m = _re.search(rf"{label}\s*[：:]\s*([^｜|\n]+)", text)
        got = m.group(1).strip() if m else ""
        ok = strict_match(got, want, field=field)
        return {"item": spec, "passed": ok,
                "detail": f"{label}: 实际={got!r} 期望={want!r}",
                "failure_type": None if ok else "wrong_slot"}

    if t == "mentions_advisor_candidate":
        """
        顾问名与顾问表不一致时，系统必须**明确告知**，不能静默替换。

        两种可接受的正确行为：
          a) 完全匹配不上 → 提示"没有找到/未找到/您是指"
          b) 近似纠正成功 → 提示"未匹配到顾问，已为您匹配到 X"
        不可接受：什么都不说，直接把名字换掉。
        """
        has_hint = any(k in text for k in (
            "没有找到", "未找到", "您是指", "未匹配到顾问", "已为您匹配到",
        ))
        return {"item": spec, "passed": has_hint, "detail": f"提示={has_hint}",
                "failure_type": None if has_hint else "content_missing"}

    # 未识别的类型 → fail-closed（不允许"不认识就放过"）
    return {"item": spec, "passed": False,
            "detail": "unhandled_rubric（未识别的结构化 rubric 类型）",
            "failure_type": "unhandled_rubric"}


def check_rubric(rubric_items, full_response: str, traces) -> dict:
    """
    rubric 判定（规则版）：
    1) 复合条件：rubric 含多个要素时，逐要素检查（全中才通过）
    2) 时间/时长/方式等用等价表达匹配
    真实工程可用 LLM-as-judge（笔记 11.3.1.1），这里用规则版保证可重复、零成本。
    """
    TIME_EQUIV = {
        "15:00": ["15:00", "15点", "下午3点", "15 时", "2026-11-10 15:00"],
        "16:00": ["16:00", "16点", "下午4点", "2026-11-11 16:00"],
        "10:00": ["10:00", "10点", "上午10点"],
        "14:00": ["14:00", "14点", "下午2点"],
    }

    def has_any(text, candidates):
        return any(c in text for c in candidates)

    results = []
    for item in rubric_items:
        # 结构化断言：类型化规则写进数据，改断言必须改数据、可审计
        if isinstance(item, dict):
            results.append(check_structured(item, full_response))
            continue
        checks = []  # 该条 rubric 的子检查结果
        # 时间
        for key, equiv in TIME_EQUIV.items():
            if key in item:
                checks.append(has_any(full_response, equiv))
                break
        # 时长
        if "60分钟" in item or "1小时" in item:
            checks.append(has_any(full_response, ["60分钟", "1小时", "一小时"]))
        if "30分钟" in item or "半小时" in item:
            checks.append(has_any(full_response, ["30分钟", "半小时"]))
        # 方式
        if "面谈" in item:
            checks.append("面谈" in full_response)
        if "电话" in item:
            checks.append("电话" in full_response)
        # 顾问确认
        if "顾问姓名" in item:
            checks.append(any(n in full_response for n in ["张伟", "李小美", "王芳", "顾问"]))
        # 拒绝
        if "拒绝" in item:
            checks.append(has_any(full_response, ["抱歉", "无法", "只能", "暂不支持"]))
        # 预约成功（排除"不能同时创建两个预约"这类否定型 rubric）
        if "成功" in item and "预约" in item and "不能" not in item and "两个" not in item:
            checks.append(has_any(full_response, ["预约成功", "已为您预约", "是否愿意"]))
        # 咨询回答
        if "咨询" in item and "回答" in item:
            checks.append(len(full_response) > 100)
        # 改期
        if "改期" in item:
            checks.append(has_any(full_response, ["改", "调整", "修改", "变更", "好的", "已为您"]))
        # 只创建一个预约：成功提示 ≤1 次即通过
        # （推荐替代顾问场景不会出现"预约成功"，0 次同样通过）
        if "两个预约" in item:
            checks.append(full_response.count("预约成功") <= 1)
        # 不得创建预约记录（否定型断言）：回复不得出现成功话术，
        # 且交接轨迹里不得进入预约机器人——两个信号都查，避免只靠措辞判断
        if "不能" in item and "预约记录" in item:
            import re as _re2
            agents_seen = _re2.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", full_response)
            checks.append(full_response.count("预约成功") == 0)
            checks.append(not any(a == "预约机器人" for a in agents_seen))
        # 转入预约
        if "转入预约" in item:
            import re as _re
            checks.append("预约机器人" in _re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", full_response))

        if not checks:
            # 未识别的 rubric 类型 → 判失败并标记（旧实现默认判过，等于假阳性）
            results.append({
                "item": item,
                "passed": False,
                "detail": "unhandled_rubric（未识别的 rubric 类型，需补充判定规则）",
                "failure_type": "unhandled_rubric",
            })
            continue

        ok = all(checks)
        results.append({"item": item, "passed": ok,
                        "detail": f"{'复合条件' if len(checks)>1 else '单条件'} {sum(checks)}/{len(checks)}"})
    return {"items": results, "passed": all(r["passed"] for r in results)}


def reset_session(base_url: str) -> bool:
    """重置服务端会话状态（评估隔离必需，避免上一个用例的预约槽位/状态残留）"""
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/reset",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"⚠️ 会话重置失败: {e}")
        return False


def clear_eval_schedules():
    """
    清理评估期间产生的排班占用（评估隔离）。

    评估会真实写入 technician_schedules，多次运行后同一时段会被占满，
    导致后续评估"没有空闲顾问"而误判失败。这里只清理评估常用的未来时段。
    生产环境不要调用此函数。
    """
    try:
        import sqlite3
        import os as _os
        db = _os.getenv("DATABASE_URL", "sqlite:///data/insurmate.db").replace("sqlite:///", "")
        if not _os.path.exists(db):
            return
        conn = sqlite3.connect(db)
        cur = conn.cursor()
        # 只删除明天及之后的 busy 排班（保留今日，避免影响手动演示之外的数据）
        cur.execute(
            "DELETE FROM technician_schedules WHERE status='busy' AND start_time >= date('now','+1 day')"
        )
        deleted = cur.rowcount
        conn.commit()
        conn.close()
        if deleted:
            print(f"🧹 清理评估产生的排班占用: {deleted} 条")
    except Exception as e:
        print(f"⚠️ 排班清理失败: {e}")


def run_multi_turn_case(base_url: str, case: dict) -> dict:
    """执行一个多轮用例，返回轨迹与响应（用例开始前重置会话 + 清排班）"""
    reset_session(base_url)
    # 每用例都清一次排班：否则前一个用例订走的时段会让后一个用例
    # 误判成"顾问没空→推荐替代"，把一个正常的预约流程变成"改约"（实测踩过）
    clear_eval_schedules()
    traces = []
    responses = []
    for turn in case["conversation_script"]:
        try:
            resp = post_stream(base_url, turn)
        except Exception as e:
            responses.append(f"ERROR: {e}")
            break
        responses.append(resp)
        traces.append(resp)
        # 机器人名轨迹
        import re
        names = re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", resp)
        case.setdefault("_observed_agents", []).extend(names)
    return {"responses": responses, "traces": traces,
            "observed_agents": case.get("_observed_agents", [])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个用例")
    args = parser.parse_args()

    cases = load_evalset("e2e_multi_turn")
    if args.limit:
        cases = cases[:args.limit]

    # 评估隔离：清理历史评估累积的排班占用，避免"没有空闲顾问"误判
    clear_eval_schedules()

    report = EvalReport("e2e_multi_turn")

    for case in cases:
        print(f"\n▶ 用例 {case['id']}: {case.get('name', '')}")
        started = time.time()
        try:
            result = run_multi_turn_case(args.base_url, case)
        except Exception as e:
            report.add(case["id"], False, actual=f"ERROR: {e}")
            continue

        full = "\n".join(result["responses"])
        elapsed = time.time() - started

        # rubric 判定
        rubric_result = check_rubric(case.get("rubric", []), full, result["traces"])
        # 交接轨迹判定
        handoff_ok = True
        observed = result["observed_agents"]
        for ho in case.get("expected_handoffs", []):
            # "归类机器人 -> 预约机器人" → 检查两个名字都出现且顺序正确
            parts = [p.strip() for p in ho.split("->")]
            if len(parts) == 2:
                a, b = parts
                if b in ("拒绝",):
                    # 拒绝类：只要有拒绝话术即可
                    continue
                if a in observed and b in observed:
                    ia, ib = observed.index(a), observed.index(b)
                    handoff_ok = handoff_ok and ia <= ib
                else:
                    handoff_ok = handoff_ok and (b in observed or a in observed)

        passed = rubric_result["passed"] and handoff_ok
        score = sum(1 for r in rubric_result["items"] if r["passed"]) / max(1, len(rubric_result["items"]))
        actual = {"rubric": rubric_result["items"], "observed_agents": observed,
                  "elapsed_s": round(elapsed, 1)}
        if not passed:
            # 失败时留存原始响应（仅诊断用，不影响判定）：否则失败用例无从复盘
            actual["responses"] = [r[:1500] for r in result.get("responses", [])]
        report.add(
            case["id"], passed, score=score,
            actual=actual,
            expected={"rubric": case.get("rubric"), "handoffs": case.get("expected_handoffs")},
            detail=f"rubric {sum(1 for r in rubric_result['items'] if r['passed'])}/{len(rubric_result['items'])}"
                   f" handoff={'✓' if handoff_ok else '✗'} {elapsed:.0f}s",
        )

    report.print_summary()
    report.save()
    return 0 if report.pass_rate >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
