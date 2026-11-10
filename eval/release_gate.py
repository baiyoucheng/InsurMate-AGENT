"""
发布闸门 —— 读取最近一次评估报告，按阈值判定"能否上线"

对应笔记 11.3.5.1（发布闸门卡什么）：
- 质量/成功率：端到端成功率、关键任务通过率
- 轨迹/工具：交接正确率
- 成本/效率：P95 延迟、平均步数
- 安全：误拒率（无关请求被正确拒绝）

用法：
    python eval/release_gate.py                    # 使用 eval_reports 下最新报告
    python eval/release_gate.py --fail-on-missing  # 缺少某套件报告也视为失败
"""

import os
import sys
import json
import glob
import argparse
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(ROOT, "eval_reports")

# 闸门阈值（可根据业务调整）
# 注意：api/eval_api.py 直接从这个字典导入 —— 单一来源，避免两处漂移
GATES = {
    "component_intent": {"min_pass_rate": 0.85, "label": "意图分类准确率"},
    "component_appointment_extract": {"min_pass_rate": 0.70, "label": "预约抽取正确率"},
    "component_rag_retrieval": {"min_pass_rate": 0.60, "label": "RAG 检索命中率"},
    "e2e_multi_turn": {"min_pass_rate": 0.50, "label": "端到端多轮成功率"},
    "multi_agent_handoff": {"min_pass_rate": 0.75, "label": "多 Agent 交接正确率"},
    "multi_agent_ablation": {"min_pass_rate": 0.50, "label": "跨域消融正确率"},
}


def latest_report(suite: str):
    """取某套件最新报告"""
    pattern = os.path.join(REPORT_DIR, f"{suite}_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    with open(files[-1], encoding="utf-8") as f:
        return json.load(f)


def gated_rate(report: dict) -> float:
    """
    闸门判定用的通过率：优先进**多轮均值**。

    旧实现读 pass_rate（= 首轮分数），--runs 10 里 9 次失败但首轮碰巧成功就照样放行。
    """
    mean = report.get("mean_pass_rate")
    if isinstance(mean, (int, float)):
        return float(mean)
    return float(report.get("pass_rate", 0) or 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-on-missing", action="store_true", default=True,
                        help="缺少报告也视为闸门失败（默认开启）")
    parser.add_argument("--allow-missing", dest="fail_on_missing", action="store_false",
                        help="允许缺少报告（仅本地调试用）")
    args = parser.parse_args()

    print("=" * 62)
    print(f"发布闸门检查  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 62)

    failures, skipped = [], []

    for suite, gate in GATES.items():
        report = latest_report(suite)
        label = gate["label"]
        threshold = gate["min_pass_rate"]

        if not report:
            if args.fail_on_missing:
                failures.append(f"{suite}（{label}）：缺少评估报告")
                print(f"❌ {label:<20} 缺少评估报告")
            else:
                skipped.append(suite)
                print(f"⏭  {label:<20} 跳过（无报告）")
            continue

        rate = gated_rate(report)
        passed = rate >= threshold
        mark = "✅" if passed else "❌"
        extra = ""
        if report.get("mean_pass_rate") is not None:
            extra = f"  [最新单轮 {report.get('pass_rate', 0):.1%}，取 {report['meta'].get('n_runs', '?')} 轮均值]"
        print(f"{mark} {label:<20} {rate:.1%}  (阈值 {threshold:.0%})"
              f"  [{report.get('passed')}/{report.get('total')}]{extra}")
        if not passed:
            failures.append(f"{suite}（{label}）：{rate:.1%} < {threshold:.0%}")

    print("-" * 62)
    if failures:
        print("🚫 发布闸门未通过，阻塞发布。失败项：")
        for f in failures:
            print(f"   - {f}")
        print("\n请修复后重新运行完整评估：")
        print("   python eval/run_component_eval.py")
        print("   python eval/run_e2e_eval.py")
        print("   python eval/run_multi_agent_eval.py")
        print("=" * 62)
        return 1

    print("✅ 发布闸门通过，可以上线。")
    if skipped:
        print(f"   （{len(skipped)} 个套件因无报告被跳过：{', '.join(skipped)}）")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
