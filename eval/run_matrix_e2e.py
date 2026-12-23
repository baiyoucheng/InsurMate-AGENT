"""
业务 × 信息完整度 正交矩阵 端到端评估（走真实 /chat/stream 链路）

矩阵维度：
- business     业务：咨询-知识 / 咨询-顾问资料 / 咨询-顾问档期 / 预约 / 复合 / 统计上报 / 无关 / 确认节点五意图
- completeness 信息完整度：一次说全 / 部分信息 / 极少模糊 / 错误不存在 / 变更改期 / 重复确认

用法：
    # 先启动服务（Prism 可选，离线自动降级）
    python eval/run_matrix_e2e.py --base-url http://127.0.0.1:8765
    python eval/run_matrix_e2e.py --only 预约
    python eval/run_matrix_e2e.py --id m09-appointment-complete
"""

import os
import sys
import re
import json
import time
import sqlite3
import argparse
import urllib.request
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_utils import load_evalset
from eval.run_e2e_eval import post_stream
from eval.run_consultation_compare import setup_busy_slot, cleanup_busy_slots

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_reports")


def _db_path() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///data/insurmate.db").replace("sqlite:///", "")


def reset_session_new(base_url: str) -> bool:
    """隔离用：重置状态机/槽位并开启新会话（避免上一个用例的账本上下文泄漏）"""
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/reset?new_session=true",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"⚠️ 会话重置失败: {e}")
        return False


def snapshot_appointment_ids() -> set:
    """记录当前排班表里的 appointment_id 集合（用例结束后只删新增的）"""
    try:
        conn = sqlite3.connect(_db_path())
        rows = conn.execute(
            "SELECT appointment_id FROM technician_schedules WHERE appointment_id IS NOT NULL"
        ).fetchall()
        conn.close()
        return {r[0] for r in rows}
    except Exception as e:
        print(f"⚠️ 快照排班失败: {e}")
        return set()


def cleanup_new_appointments(before: set) -> None:
    """只删用例期间新增的预约行，保留库里原有数据"""
    try:
        conn = sqlite3.connect(_db_path())
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT id, appointment_id FROM technician_schedules WHERE appointment_id IS NOT NULL"
        ).fetchall()
        new_ids = [r[0] for r in rows if r[1] not in before]
        if new_ids:
            cur.executemany("DELETE FROM technician_schedules WHERE id = ?",
                            [(i,) for i in new_ids])
            conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ 清理新预约失败: {e}")


def check_matrix_rubric(rubric: list, resp: str) -> dict:
    """结构化 rubric 判定：contains_all / any_of / not_contains / booking_count / tool_called"""
    text = resp or ""
    tool_names = re.findall(r"ReAct 调用工具：(\w+)\(", text)
    items = []
    for item in rubric or []:
        t = item.get("type")
        values = item.get("values") or []
        ok, detail = False, ""
        if t == "contains_all":
            missing = [v for v in values if v not in text]
            ok = not missing
            detail = f"缺少 {missing}" if missing else "ok"
        elif t == "any_of":
            hit = [v for v in values if v in text]
            ok = bool(hit)
            detail = f"命中 {hit[0]}" if ok else f"未命中任一 {values}"
        elif t == "not_contains":
            hit = [v for v in values if v in text]
            ok = not hit
            detail = "ok" if ok else f"出现了不该有的 {hit}"
        elif t == "booking_count":
            n = text.count("已为您预约")
            want = item.get("equals", 1)
            ok, detail = n == want, f"下单 {n} 次（应为 {want}）"
        elif t == "tool_called":
            names = item.get("names") or []
            hit = [n for n in names if n in tool_names]
            ok = bool(hit)
            detail = f"工具命中 {hit}" if ok else f"未调用期望工具 {names}（实际 {tool_names}）"
        else:
            ok, detail = False, f"未知 rubric 类型 {t}（fail-closed）"
        items.append({"type": t, "values": values, "passed": ok, "detail": detail})
    return {"passed": all(i["passed"] for i in items), "items": items}


def run_case(base_url: str, case: dict) -> dict:
    reset_session_new(base_url)
    before_appts = snapshot_appointment_ids()
    if case.get("setup_busy"):
        setup_busy_slot(case["setup_busy"])

    started = time.time()
    transcript = []
    error = None
    try:
        for turn in case.get("script") or []:
            resp = post_stream(base_url, turn, timeout=300)
            transcript.append(resp)
    except Exception as e:
        error = str(e)
    elapsed = time.time() - started

    if case.get("setup_busy"):
        cleanup_busy_slots()
    cleanup_new_appointments(before_appts)

    full = "\n".join(transcript)
    verdict = (check_matrix_rubric(case.get("rubric") or [], full) if not error
               else {"passed": False, "items": [{"type": "error", "detail": error}]})
    tool_names = re.findall(r"ReAct 调用工具：(\w+)\(", full)
    return {
        "id": case["id"],
        "business": case.get("business"),
        "completeness": case.get("completeness"),
        "script": case.get("script"),
        "passed": bool(verdict["passed"]) and not error,
        "error": error,
        "elapsed_s": round(elapsed, 2),
        "rubric_items": verdict["items"],
        "tool_calls": tool_names,
        "reply_text": re.sub(r"\[(?:THOUGHT|REPLY|STATE)\]\[[^\]]*\]", "", full).strip()[:1500],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--only", default=None, help="只跑某业务分类")
    parser.add_argument("--id", default=None, help="只跑某个用例 id")
    args = parser.parse_args()

    cases = load_evalset("e2e_matrix")
    if args.only:
        cases = [c for c in cases if args.only in (c.get("business") or "")]
    if args.id:
        cases = [c for c in cases if c["id"] == args.id]
    print(f"加载正交矩阵测试集：{len(cases)} 条", flush=True)

    results = []
    try:
        for idx, case in enumerate(cases, 1):
            r = run_case(args.base_url, case)
            results.append(r)
            mark = "✅" if r["passed"] else "❌"
            print(f"{mark} [{idx}/{len(cases)}] {r['id']} ({r['business']} / {r['completeness']}) "
                  f"{r['elapsed_s']}s tools={r['tool_calls']}", flush=True)
            if not r["passed"]:
                print(f"   明细: {r['rubric_items']}", flush=True)
                print(f"   回复: {r['reply_text'][:240]!r}", flush=True)
    finally:
        cleanup_busy_slots()

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_business = {}
    for r in results:
        e = by_business.setdefault(r["business"], {"total": 0, "passed": 0})
        e["total"] += 1; e["passed"] += int(r["passed"])
    report = {
        "suite": "e2e_matrix",
        "started_at": datetime.now().isoformat(),
        "total": total, "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_business": by_business,
        "results": results,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"e2e_matrix_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n通过 {passed}/{total} ({report['pass_rate']:.1%})")
    print(f"📄 报告已保存: {path}")


if __name__ == "__main__":
    main()
