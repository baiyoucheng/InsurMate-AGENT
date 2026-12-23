"""
咨询域 A/B 对比评估：workflow 基线（开关关）vs 有界 ReAct（开关开）

流程：
1. 通过 PUT /api/system/rag-config 切换 consultation_react_enabled
2. 每条用例前 POST /chat/reset（会话隔离）；带 setup_busy 的用例先插一条临时忙碌排班，跑完删除
3. POST /chat/stream，记录回复全文、耗时、[THOUGHT] 轨迹、ReAct 工具调用名
4. 按 evalsets/consultation.jsonl 的结构化 rubric 判分
5. 生成 eval_reports/consultation_compare_*.json 及 off/on 对比表

用法：
    # 先启动服务：uvicorn app:app --port 8765
    python eval/run_consultation_compare.py --base-url http://127.0.0.1:8765
    python eval/run_consultation_compare.py --base-url ... --only off
"""

import os
import sys
import re
import json
import time
import argparse
import sqlite3
import urllib.request
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_utils import load_evalset
from eval.run_e2e_eval import post_stream, reset_session

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_reports")
BUSY_SENTINEL = 987654321  # 临时排班的 appointment_id 标记（跑完按它清理）


# ============================ 配置切换 ============================

def set_react_enabled(base_url: str, enabled: bool) -> bool:
    payload = {"consultation_react_enabled": bool(enabled)}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/system/rag-config",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            ok = r.status == 200
            if ok:
                body = json.loads(r.read().decode("utf-8", errors="ignore"))
                got = (body.get("config") or {}).get("consultation_react_enabled")
                if got is not enabled:
                    print(f"⚠️ 开关设置未生效：期望 {enabled}，服务端返回 {got}")
                    return False
            return ok
    except Exception as e:
        print(f"⚠️ 切换 consultation_react_enabled 失败: {e}")
        return False


def get_rag_config(base_url: str) -> dict:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/system/rag-config", timeout=15) as r:
            return (json.loads(r.read().decode("utf-8", errors="ignore")) or {}).get("config") or {}
    except Exception as e:
        print(f"⚠️ 读取 rag-config 失败: {e}")
        return {}


# ============================ 临时排班（档期用例隔离） ============================

def _db_path() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///data/insurmate.db").replace("sqlite:///", "")


def setup_busy_slot(spec: dict) -> bool:
    """在真实库里给某顾问插一条临时 busy 排班（appointment_id=BUSY_SENTINEL，跑完清理）"""
    try:
        db = _db_path()
        day = (datetime.now() + timedelta(days=int(spec.get("offset_days", 1)))).date()
        hh, mm = [int(x) for x in str(spec.get("start", "15:00")).split(":")]
        start = datetime(day.year, day.month, day.day, hh, mm)
        end = start + timedelta(minutes=int(spec.get("duration_minutes", 60)))
        conn = sqlite3.connect(db)
        cur = conn.cursor()
        cur.execute("SELECT id FROM technicians WHERE name = ?", (spec.get("technician", "张伟"),))
        row = cur.fetchone()
        if not row:
            conn.close()
            return False
        tech_id = row[0]
        # 先清掉同 sentinel 的旧行
        cur.execute("DELETE FROM technician_schedules WHERE appointment_id = ?", (BUSY_SENTINEL,))
        cur.execute(
            "INSERT INTO technician_schedules (technician_id, start_time, end_time, status, appointment_id) "
            "VALUES (?, ?, ?, 'busy', ?)",
            (tech_id, start.strftime("%Y-%m-%d %H:%M:%S.000000"),
             end.strftime("%Y-%m-%d %H:%M:%S.000000"), BUSY_SENTINEL),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"⚠️ 插入临时排班失败: {e}")
        return False


def cleanup_busy_slots() -> None:
    try:
        conn = sqlite3.connect(_db_path())
        cur = conn.cursor()
        cur.execute("DELETE FROM technician_schedules WHERE appointment_id = ?", (BUSY_SENTINEL,))
        deleted = cur.rowcount
        conn.commit()
        conn.close()
        if deleted:
            print(f"🧹 清理临时档期 {deleted} 条")
    except Exception as e:
        print(f"⚠️ 清理临时档期失败: {e}")


# ============================ rubric 判定 ============================

def check_consult_rubric(rubric: list, resp: str) -> dict:
    """结构化 rubric 判定（contains_all / any_of / not_contains）"""
    text = resp or ""
    items = []
    for item in rubric or []:
        t = item.get("type")
        values = item.get("values") or []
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
        else:
            ok = False
            detail = f"未知 rubric 类型 {t}（fail-closed）"
        items.append({"type": t, "values": values, "passed": ok, "detail": detail})
    return {"passed": all(i["passed"] for i in items), "items": items}


# ============================ 轨迹解析 ============================

def parse_trace(resp: str) -> dict:
    """从流式全文解析：机器人标签序列、ReAct 工具调用、检索来源、仅 REPLY 正文"""
    text = resp or ""
    agents = re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", text)
    tool_calls = re.findall(r"ReAct 调用工具：(\w+)\(([^\n]*)", text)
    dropped = re.findall(r"ReAct (?:丢弃未知工具|参数校验失败，已丢弃|跳过重复调用)：([^\n]+)", text)
    source_notes = re.findall(r"\[THOUGHT\]\[咨询机器人\]\s*检索来源：[^\n]*", text)

    # 按标签切块：rubric 只对 REPLY 正文判分（THOUGHT 里的工具/参数名不算回答内容）
    reply_parts, thought_parts = [], []
    blocks = re.findall(
        r"\[(THOUGHT|REPLY)\]\[[^\]]*\]([\s\S]*?)(?=\[THOUGHT\]|\[REPLY\]|\[STATE|$)",
        text,
    )
    for kind, body in blocks:
        (reply_parts if kind == "REPLY" else thought_parts).append(body.strip())
    return {
        "agents": agents,
        "react_tool_calls": [{"name": n, "args": a.strip()} for n, a in tool_calls],
        "react_dropped": dropped,
        "source_notes": source_notes,
        "reply_text": "\n".join(p for p in reply_parts if p).strip(),
        "thought_text": "\n".join(p for p in thought_parts if p).strip(),
    }


# ============================ 单模式运行 ============================

def run_mode(base_url: str, mode: str, cases: list) -> dict:
    """mode: 'off'（基线）| 'on'（ReAct）。返回结果列表与汇总"""
    enabled = mode == "on"
    if not set_react_enabled(base_url, enabled):
        raise RuntimeError(f"无法切换开关到 {enabled}")
    print(f"\n▶ 模式 {mode}（consultation_react_enabled={enabled}）")

    results = []
    for case in cases:
        reset_session(base_url)
        if case.get("setup_busy"):
            setup_busy_slot(case["setup_busy"])
        started = time.time()
        error = None
        resp = ""
        try:
            resp = post_stream(base_url, case["input"], timeout=240)
        except Exception as e:
            error = str(e)
        elapsed = time.time() - started
        if case.get("setup_busy"):
            cleanup_busy_slots()

        verdict = check_consult_rubric(case.get("rubric") or [], resp) if not error else {
            "passed": False, "items": [{"detail": f"ERROR: {error}"}]
        }
        trace = parse_trace(resp)
        tool_names = [c["name"] for c in trace["react_tool_calls"]]
        expected_tools = case.get("expected_tools") or []
        result = {
            "case_id": case["id"],
            "category": case.get("category"),
            "input": case["input"],
            "passed": bool(verdict["passed"]) and not error,
            "error": error,
            "elapsed_s": round(elapsed, 2),
            "rubric_items": verdict["items"],
            "reply_text": trace["reply_text"][:1200],
            "agents": trace["agents"],
            "react_tool_calls": trace["react_tool_calls"],
            "react_tool_names": tool_names,
            "react_dropped": trace["react_dropped"],
            "source_notes": trace["source_notes"],
            "expected_tools": expected_tools,
            "expected_tools_hit": all(t in tool_names for t in expected_tools) if (enabled and expected_tools) else None,
        }
        results.append(result)
        mark = "✅" if result["passed"] else "❌"
        extra = f" tools={tool_names}" if enabled else ""
        print(f"  {mark} {case['id']} [{case.get('category')}] {elapsed:.1f}s{extra}")
        if not result["passed"]:
            print(f"     明细: {verdict['items']}")
            print(f"     回复: {result['reply_text'][:200]}")
    return summarize(mode, results)


def summarize(mode: str, results: list) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_cat = {}
    for r in results:
        cat = r["category"] or "unknown"
        e = by_cat.setdefault(cat, {"total": 0, "passed": 0})
        e["total"] += 1
        e["passed"] += int(r["passed"])
    latencies = sorted(r["elapsed_s"] for r in results)
    return {
        "mode": mode,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_category": by_cat,
        "latency_s": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0,
            "p50": latencies[int(len(latencies) * 0.5)] if latencies else 0,
            "max": latencies[-1] if latencies else 0,
        },
        "tool_call_total": sum(len(r["react_tool_calls"]) for r in results),
        "results": results,
    }


# ============================ 对比输出 ============================

def print_compare(off: dict, on: dict):
    print("\n" + "=" * 78)
    print("咨询域 A/B 对比：基线 workflow vs 有界 ReAct")
    print("=" * 78)
    print(f"{'模式':<8}{'通过率':<12}{'平均耗时':<12}{'工具调用总数':<14}{'类别明细'}")
    for m in (off, on):
        cats = "  ".join(f"{k}:{v['passed']}/{v['total']}" for k, v in m["by_category"].items())
        print(f"{m['mode']:<8}{m['passed']}/{m['total']} ({m['pass_rate']:.1%})"
              f"  {m['latency_s']['avg']}s"
              f"       {m['tool_call_total']:<14}{cats}")
    print("-" * 78)
    off_map = {r["case_id"]: r for r in off["results"]}
    on_map = {r["case_id"]: r for r in on["results"]}
    for cid in off_map:
        o, n = off_map.get(cid), on_map.get(cid)
        if not o or not n:
            continue
        delta = ("基线✅→ReAct❌" if o["passed"] and not n["passed"]
                 else "基线❌→ReAct✅" if not o["passed"] and n["passed"]
                 else "同")
        if delta != "同":
            print(f"  变化 {cid}: {delta}  | off={o['reply_text'][:80]!r} | on={n['reply_text'][:80]!r}")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--only", choices=["off", "on"], default=None)
    args = parser.parse_args()

    cases = load_evalset("consultation")
    print(f"加载咨询对比评测集：{len(cases)} 条")

    cfg_before = get_rag_config(args.base_url)
    print(f"当前配置 consultation_react_enabled={cfg_before.get('consultation_react_enabled')}")

    off = on = None
    try:
        if args.only in (None, "off"):
            off = run_mode(args.base_url, "off", cases)
        if args.only in (None, "on"):
            on = run_mode(args.base_url, "on", cases)
    finally:
        cleanup_busy_slots()

    report = {
        "suite": "consultation_compare",
        "started_at": datetime.now().isoformat(),
        "base_url": args.base_url,
        "off": off,
        "on": on,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"consultation_compare_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已保存: {path}")

    if off and on:
        print_compare(off, on)
        better = (on["pass_rate"] > off["pass_rate"]
                  and on["by_category"].get("knowledge", {}).get("passed", 0)
                  >= off["by_category"].get("knowledge", {}).get("passed", 0))
        print(f"\n判定：ReAct 通过率 {on['pass_rate']:.1%} vs 基线 {off['pass_rate']:.1%} → "
              f"{'ReAct 更好' if better else '未严格更好，保持开关默认关闭'}")


if __name__ == "__main__":
    main()
