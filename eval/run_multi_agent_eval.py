"""
多 Agent 协作评估 —— 交接轨迹 + 消融实验

对应笔记 11.3.4.4：
- 方法一：交接轨迹评测（谁该把什么交给谁）
- 方法二：消融评测（去掉某个 Agent 看成功率/成本变化）
- 方法三：过程监控（重复调用、无效交接）

用法：
    python eval/run_multi_agent_eval.py --base-url http://127.0.0.1:8765
    python eval/run_multi_agent_eval.py --base-url ... --ablate sub_agent   # 消融：关闭动态子 Agent
"""

import os
import sys
import re
import time
import argparse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_utils import EvalReport, load_evalset
from eval.run_e2e_eval import post_stream, reset_session


# 交接轨迹测试用例
HANDOFF_CASES = [
    {
        "id": "handoff-001",
        "name": "预约请求应转给预约机器人",
        "input": "我想预约明天下午3点的重疾险咨询，1小时，面谈",
        "expected_chain": ["归类机器人", "预约机器人"],
        "forbidden": ["咨询机器人"],
    },
    {
        "id": "handoff-002",
        "name": "咨询请求应转给咨询机器人",
        "input": "重疾险有什么保障？",
        "expected_chain": ["归类机器人", "咨询机器人"],
        "forbidden": ["预约机器人"],
    },
    {
        "id": "handoff-003",
        "name": "工作上报应返回确认（不转预约/咨询）",
        "input": "我已完成了和王先生的保险咨询",
        "expected_chain": ["归类机器人"],
        "forbidden": ["预约机器人", "咨询机器人"],
    },
    {
        "id": "handoff-004",
        "name": "无关请求应被拒绝",
        "input": "今天天气怎么样？",
        "expected_chain": ["归类机器人"],
        "forbidden": [],
    },
]

# 复杂咨询（应触发动态子 Agent）
COMPLEX_CASE = {
    "id": "ablation-complex",
    "input": "我想对比一下重疾险和医疗险的保障范围、免赔额和理赔流程，分别有什么优缺点？",
}


def extract_agents(text: str) -> list:
    return re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", text or "")


# 交接成功时不该出现的失败话术
_FAILURE_PHRASES = (
    "没有找到", "未找到", "抱歉", "解析失败", "系统错误",
    "暂不支持该类型任务", "处理失败", "服务暂时不可用",
)


def check_chain(observed: list, expected: list, forbidden: list,
                response_text: str = "") -> dict:
    """
    检查交接链：期望顺序出现 + 禁止的 Agent 未出现 **+ 回复内容不是失败话术**。

    旧实现只看机器人名字顺序，所以"预约失败，系统错误"也能拿满分——
    交接评测退化成"是否打了标签"。
    """
    order_ok, pos = True, 0
    for name in expected:
        try:
            idx = observed.index(name, pos)
            pos = idx + 1
        except ValueError:
            order_ok = False
            break
    forbidden_hit = [f for f in forbidden if f in observed]

    # 内容断言：只有当本用例"本该完成业务"（期望链里含预约/咨询机器人）时，
    # 出现失败话术才算失败。否则会误伤「无关请求应被拒绝」这类用例——
    # 它的正确输出本身就是"暂不支持该类型任务"。
    business_expected = any(
        name in ("预约机器人", "咨询机器人") for name in (expected or [])
    )
    hit_phrases = []
    if business_expected:
        hit_phrases = [p for p in _FAILURE_PHRASES if p in (response_text or "")]

    reasons = []
    if not order_ok:
        reasons.append("交接顺序/缺失")
    if forbidden_hit:
        reasons.append(f"命中禁止 Agent {forbidden_hit}")
    if hit_phrases:
        reasons.append(f"出现失败话术 {hit_phrases}")

    return {
        "order_ok": order_ok,
        "forbidden_hit": forbidden_hit,
        "failure_phrases": hit_phrases,
        "failure_reason": "; ".join(reasons),
        "passed": order_ok and not forbidden_hit and not hit_phrases,
    }


def _parse_workers(resp: str) -> list:
    """从「已并行完成 N 个子任务：a、b、c」里解析实际运行的 worker"""
    m = re.search(r"已并行完成\s*(\d+)\s*个子任务：([^\（\(]+)", resp or "")
    return [w.strip() for w in m.group(2).split("、")] if m else []


def evaluate_composite_case(case: dict, resp: str, excluded_workers=None) -> dict:
    """
    按 composite.jsonl 里一直被忽略的 `expected_workers` + `rubric` 判定。

    旧实现只判 `len(resp) > 200`，所以"暂无该问题的知识"（很短的道歉）也过，
    而恰恰是答非所问——这正是用户指出"100% 不可能"的一处。

    excluded_workers：消融 OFF 组中被故意关闭的 worker 名。
    它们本来就不会出现在 workers_run 里，不能再要求"必须运行"
    （否则消融组必然误判失败——comp-005-off 在 2026-11-10 就有此失败）。
    """
    workers_run = _parse_workers(resp)
    excluded = set(excluded_workers or ())
    expected_workers = [w for w in (case.get("expected_workers") or []) if w not in excluded]
    missing_workers = [w for w in expected_workers if w not in workers_run]

    # rubric：每条必须能在回复里找到支撑
    rubric = case.get("rubric") or []
    failed_items = []
    for item in rubric:
        if not _rubric_item_satisfied(item, resp):
            failed_items.append(item)

    triggered = "检测到复合任务" in (resp or "")
    passed = triggered and not missing_workers and not failed_items

    if not triggered:
        ftype = "composite_incomplete"
    elif missing_workers:
        ftype = "handoff_wrong"
    elif failed_items:
        # 「暂无该问题的知识」属于内容缺失
        ftype = "content_missing"
    else:
        ftype = None

    return {
        "passed": passed,
        "triggered": triggered,
        "workers_run": workers_run,
        "missing_workers": missing_workers,
        "failed_rubric": failed_items,
        "failure_type": ftype,
    }


def _rubric_item_satisfied(item: str, resp: str) -> bool:
    """
    composite rubric 的最小语义判定。

    rubric 形如「必须回答重疾险保障内容」「必须给出顾问建议或询问是否预约」，
    这里按关键信号检查，并要求回复不是纯道歉。
    """
    if not resp:
        return False
    # 纯道歉/暂无 → 任何 rubric 都不满足
    if "暂无该问题" in resp or "抱歉" in resp:
        return False

    if "顾问" in item and ("推荐" in item or "建议" in item):
        return "推荐顾问" in resp or "顾问" in resp
    if "预约" in item:
        return "预约" in resp
    if "保障" in item:
        return any(k in resp for k in ("保障", "重疾", "免赔额", "条款"))
    if "档期" in item or "专长" in item:
        return "顾问" in resp or "档期" in resp or "擅长" in resp
    if "免赔额" in item:
        return "免赔额" in resp
    if "材料" in item:
        return "材料" in resp
    if "网点" in item:
        return "网点" in resp or "地址" in resp or "营业" in resp
    if "区别" in item or "特点" in item:
        return len(resp) > 60  # 有实质内容而非一句道歉
    if "孩子" in item or "保障型" in item:
        return "孩子" in resp or "保障型" in resp or "少儿" in resp
    # 兜底：有实质长度即视为有回答（保持宽松，但已排除道歉场景）
    return len(resp) > 80


def _run_ablation(base_url: str, ablate: str, report: EvalReport) -> EvalReport:
    """
    真消融实验：通过 API 真开关 composite_workers，对比 ON / OFF 两组。

    ablate: 逗号分隔的 worker 名（memory / history / technician / knowledge）
    指标：触发率、耗时、回答字数、是否同时覆盖知识+预约
    """
    import json as _json

    targets = [t.strip() for t in ablate.split(",") if t.strip()]
    if not targets:
        return report

    def set_workers(enabled: bool):
        payload = {"composite_workers": {t: enabled for t in targets}}
        req = urllib.request.Request(
            base_url.rstrip("/") + "/api/system/rag-config",
            data=_json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status == 200
        except Exception as e:
            print(f"⚠️ 消融开关设置失败: {e}")
            return False

    # 读 composite 评测集
    try:
        cases = load_evalset("composite")
    except Exception:
        cases = []

    for label, enabled in (("off", False), ("on", True)):
        ok = set_workers(enabled)
        print(f"▶ 消融组 {label}（{', '.join(targets)} = {enabled}）开关设置: {ok}")
        for case in cases:
            reset_session(base_url)
            started = time.time()
            try:
                resp = post_stream(base_url, case["input"])
            except Exception as e:
                report.add(f"{case['id']}-{label}", False, actual=f"ERROR: {e}",
                           failure_type="error")
                continue
            elapsed = time.time() - started
            # 按 composite.jsonl 里的 expected_workers + rubric 判定（旧实现只判 len>200）
            # OFF 组：被消融的 worker 从 expected_workers 中排除（它们被故意关闭）
            verdict = evaluate_composite_case(
                case, resp, excluded_workers=None if enabled else targets
            )
            workers_run = verdict["workers_run"]
            # 开关一致性：OFF 组不得出现被消融项，ON 组必须出现
            names_ok = all((t in workers_run) == enabled for t in targets)
            full = verdict["passed"] and names_ok
            report.add(
                f"{case['id']}-{label}", full,
                actual={"triggered": verdict["triggered"],
                        "workers_run": workers_run,
                        "missing_workers": verdict["missing_workers"],
                        "failed_rubric": verdict["failed_rubric"],
                        "switch_consistent": names_ok,
                        "expected_workers": {t: enabled for t in targets},
                        "elapsed_s": round(elapsed, 1), "resp_len": len(resp)},
                expected={"triggered": True, "workers_run": case.get("expected_workers"),
                          "rubric": case.get("rubric")},
                detail=(f"{label}: 触发={verdict['triggered']} 运行={workers_run} "
                        f"缺worker={verdict['missing_workers']} "
                        f"缺rubric={len(verdict['failed_rubric'])} "
                        f"开关一致={names_ok} {elapsed:.0f}s"),
                failure_type=(verdict["failure_type"]
                              or (None if names_ok else "handoff_wrong")),
            )

    # 恢复开关
    set_workers(True)
    print("✅ 消融开关已恢复")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--ablate", default="none",
                        help="真消融：逗号分隔要关闭的 worker（knowledge,technician,memory,history），如 --ablate memory")
    args = parser.parse_args()

    suite = "multi_agent_handoff" if args.ablate == "none" else "multi_agent_ablation"
    report = EvalReport(suite)
    print(f"▶ 多 Agent 协作评估（消融模式: {args.ablate}）")

    # 1) 交接轨迹评测
    for case in HANDOFF_CASES:
        reset_session(args.base_url)
        try:
            resp = post_stream(args.base_url, case["input"])
        except Exception as e:
            report.add(case["id"], False, actual=f"ERROR: {e}")
            continue
        observed = extract_agents(resp)
        chain = check_chain(observed, case["expected_chain"], case["forbidden"],
                            response_text=resp)
        report.add(
            case["id"], chain["passed"],
            actual={"observed": observed, "forbidden_hit": chain["forbidden_hit"],
                    "failure_phrases": chain["failure_phrases"]},
            expected={"chain": case["expected_chain"], "forbidden": case["forbidden"]},
            detail=(f"{case['name']} | 观察={observed} "
                    f"{'失败原因=' + chain['failure_reason'] if chain['failure_reason'] else 'OK'}"),
            failure_type=("handoff_wrong" if not chain["order_ok"]
                          else "content_missing" if chain["failure_phrases"]
                          else None),
        )

    # 2) 真消融：通过 API 真开关 composite_workers，跑 ON vs OFF 两组对照
    if args.ablate and args.ablate != "none":
        report = _run_ablation(args.base_url, args.ablate, report)

    report.print_summary()
    report.save()
    return 0 if report.pass_rate >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
