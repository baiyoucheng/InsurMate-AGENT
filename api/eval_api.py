"""
评测数据 API —— 为 /eval 看板提供报告聚合数据

数据源：eval_reports/*.json（不引入数据库，保持轻量）

口径要点（修复"全 100%"的观感问题）：
1. 闸门阈值与 `eval/release_gate.py` 同源，不再两处各写一份（曾出现 5 vs 6 不一致）
2. 展示用**多次运行的均值**（优先 mean_pass_rate），同时保留最新单轮值
3. 缺报告 = 闸门失败（旧实现缺报告也算通过）
4. 报告若早于最新 commit 或超过 7 天 → 标 stale，提示结果可能来自旧代码
"""

import os
import json
import glob
import subprocess
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException
from typing import Dict, Any, List, Optional

router = APIRouter(prefix="/api/eval", tags=["评测看板"])

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(ROOT, "eval_reports")

# 单一来源：直接从发布闸门导入，避免两处阈值长期漂移
from eval.release_gate import GATES  # noqa: E402

STALE_DAYS = 7


def _current_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=3, cwd=ROOT)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _all_reports() -> List[Dict[str, Any]]:
    """读取全部报告文件（按修改时间升序）"""
    items = []
    for path in sorted(glob.glob(os.path.join(REPORT_DIR, "*.json")),
                       key=lambda p: os.path.getmtime(p)):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            data["_file"] = os.path.basename(path)
            data["_mtime"] = os.path.getmtime(path)
            items.append(data)
        except Exception:
            continue
    return items


def _is_stale(report: Dict[str, Any], sha: str) -> bool:
    """报告是否失效：代码换过 或 太旧"""
    meta = report.get("meta") or {}
    report_sha = meta.get("git_sha")
    if report_sha and sha != "unknown" and report_sha != sha:
        return True
    finished = report.get("finished_at")
    if finished:
        try:
            if datetime.now() - datetime.fromisoformat(finished) > timedelta(days=STALE_DAYS):
                return True
        except ValueError:
            pass
    return False


def _display_rate(report: Dict[str, Any]) -> float:
    """
    展示用通过率：优先进**多次运行均值**。

    旧实现只读 pass_rate（= 第一次运行的分数），
    一次幸运的首轮就能把 --runs 10 里 9 次失败全部掩盖。
    """
    mean = report.get("mean_pass_rate")
    if isinstance(mean, (int, float)):
        return float(mean)
    return float(report.get("pass_rate", 0) or 0)


@router.get("/summary", summary="各套件结果与趋势（均值 + 失效告警）")
async def get_summary() -> Dict[str, Any]:
    """返回每个套件的均值/最新单轮/历史趋势/闸门状态/失效标记"""
    reports = _all_reports()
    sha = _current_sha()
    suites: Dict[str, Dict[str, Any]] = {}

    for r in reports:
        suite = r.get("suite", "unknown")
        entry = suites.setdefault(suite, {"suite": suite, "history": [], "latest": None})
        point = {
            "file": r.get("_file"),
            "pass_rate": r.get("pass_rate", 0),
            "mean_pass_rate": r.get("mean_pass_rate"),
            "n_runs": (r.get("meta") or {}).get("n_runs", 1),
            "total": r.get("total", 0),
            "passed": r.get("passed", 0),
            "finished_at": r.get("finished_at"),
            "stale": _is_stale(r, sha),
        }
        entry["history"].append(point)
        entry["latest"] = dict(
            point,
            meta=r.get("meta", {}),
            latency_ms=r.get("latency_ms", {}),
            failure_types=r.get("failure_types", {}),
        )

    gates = []
    for suite, gate in GATES.items():
        entry = suites.get(suite) or {}
        latest = entry.get("latest")
        if not latest:
            # 缺报告 = 失败（旧实现算通过）
            gates.append({"suite": suite, "label": gate["label"], "rate": None,
                          "threshold": gate["min_pass_rate"], "passed": False,
                          "missing": True, "stale": False})
            continue
        rate = _display_rate({**latest, "pass_rate": latest["pass_rate"]})
        stale = latest.get("stale", False)
        gates.append({
            "suite": suite, "label": gate["label"], "rate": rate,
            "latest_rate": latest["pass_rate"],
            "threshold": gate["min_pass_rate"],
            "passed": (not stale) and rate >= gate["min_pass_rate"],
            "missing": False, "stale": stale,
        })

    return {
        "status": "success",
        "suites": list(suites.values()),
        "gates": gates,
        "total_reports": len(reports),
        "code_sha": sha,
        "overall_pass": all(g["passed"] for g in gates),
    }


@router.get("/reports", summary="报告列表")
async def list_reports(suite: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    reports = _all_reports()
    if suite:
        reports = [r for r in reports if r.get("suite") == suite]
    reports = reports[-limit:]
    return {
        "status": "success",
        "count": len(reports),
        "reports": [
            {
                "file": r.get("_file"),
                "suite": r.get("suite"),
                "pass_rate": r.get("pass_rate"),
                "total": r.get("total"),
                "passed": r.get("passed"),
                "finished_at": r.get("finished_at"),
                "meta": r.get("meta", {}),
            }
            for r in reports
        ],
    }


@router.get("/reports/{filename}", summary="报告详情")
async def get_report(filename: str) -> Dict[str, Any]:
    path = os.path.join(REPORT_DIR, os.path.basename(filename))
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="报告不存在")
    try:
        with open(path, encoding="utf-8") as f:
            return {"status": "success", "report": json.load(f)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/gate", summary="发布闸门状态")
async def get_gate() -> Dict[str, Any]:
    data = await get_summary()
    gates = data["gates"]
    failures = [g for g in gates if g["passed"] is False]
    return {
        "status": "success",
        "gates": gates,
        "passed": not failures,
        "failures": [f"{g['label']}: {g['rate']:.1%} < {g['threshold']:.0%}" for g in failures],
    }


@router.get("/ablation", summary="最新消融对比")
async def get_ablation() -> Dict[str, Any]:
    """读取最新的消融报告，按 off/on 分组对比"""
    reports = [r for r in _all_reports() if r.get("suite") == "multi_agent_ablation"]
    if not reports:
        return {"status": "success", "available": False, "message": "尚无消融报告"}
    latest = reports[-1]
    rows = []
    for r in latest.get("results", []):
        actual = r.get("actual") or {}
        if not isinstance(actual, dict):
            continue
        rows.append({
            "case_id": r.get("case_id"),
            "passed": r.get("passed"),
            "triggered": actual.get("triggered"),
            "has_knowledge": actual.get("has_knowledge"),
            "has_booking": actual.get("has_booking"),
            "elapsed_s": actual.get("elapsed_s"),
        })
    return {
        "status": "success",
        "available": True,
        "file": latest.get("_file"),
        "pass_rate": latest.get("pass_rate"),
        "rows": rows,
    }
