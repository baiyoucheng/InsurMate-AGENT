"""
组件级评估 —— 意图分类 / 预约抽取 / RAG 检索

对应笔记 11.3.3（Prompt/RAG/工具调用/规划四大零件分别隔离评估）。

用法：
    python eval/run_component_eval.py                # 全部子套件
    python eval/run_component_eval.py --suite intent # 只跑意图分类
"""

import os
import sys
import json
import asyncio
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.eval_utils import (load_evalset, EvalReport, hit_at_k, mrr,
                             precision_recall, ndcg_at_k)


def strict_match(actual, expected, field: str = "") -> bool:
    """
    严格槽位匹配（取代旧的 self_contains 数字子串兜底）。

    旧实现只要数字有交集就算对："160分钟" 匹配 "60"、"2026-11-20 15:00" 匹配 "明天15:00"。
    这里按字段语义分别比：
      - duration：提取整数按数值相等（60 ≠ 160）
      - start_time：解析成 datetime 比「日期 + 时刻」
      - technician_name：去后缀后精确相等（"李" ≠ "李小美"）
      - project / 其它：子串包含（"重疾险咨询" 含 "重疾险" 是合理的）
    """
    import re

    a = str(actual or "").strip()
    e = str(expected or "").strip()
    if not a or not e:
        return False

    if field == "technician_name":
        for suffix in ("顾问", "老师", "先生", "女士"):
            a = a.replace(suffix, "")
            e = e.replace(suffix, "")
        return a.strip() == e.strip()

    if field == "duration":
        a_nums = re.findall(r"\d+", a)
        e_nums = re.findall(r"\d+", e)
        if a_nums and e_nums:
            return int(a_nums[0]) == int(e_nums[0])
        return a == e

    if field == "start_time":
        from datetime import datetime, timedelta

        def parse(text):
            text = text.replace(" ", "")
            m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})[T]?(\d{1,2}):(\d{2})", text)
            if m:
                y, mo, d, h, mi = (int(x) for x in m.groups())
                try:
                    return datetime(y, mo, d, h, mi)
                except ValueError:
                    return None
            m = re.search(r"(明天|后天|今天)?(上午|下午|晚上)?(\d{1,2})[:点]?(\d{0,2})", text)
            if m:
                day, half, h, mi = m.groups()
                h = int(h)
                if half in ("下午", "晚上") and h < 12:
                    h += 12
                mi = int(mi) if mi else 0
                offset = {"明天": 1, "后天": 2}.get(day or "", 0)
                return datetime(2000, 1, 1) + timedelta(days=offset, hours=h, minutes=mi)
            return None

        ap, ep = parse(a), parse(e)
        if ap and ep:
            return ap == ep
        return e in a or a in e

    return e in a or a in e


# 旧接口保留（外部引用可能还在用），内部已改走 strict_match
def self_contains(actual: str, expected: str) -> bool:
    return strict_match(actual, expected)


def rag_passed(texts: list, expected: list, k: int = 3) -> bool:
    """
    RAG 通过判定：命中 + 排序质量双门槛。

    旧实现 `passed = hit > 0`，3 个泛化关键词（保障/医疗/理赔）命中 1 个就算过，
    哪怕它排最后一位、内容根本答非所问。
    """
    if not texts or not expected:
        return False
    if hit_at_k(texts, expected, k=k) <= 0:
        return False
    return ndcg_at_k(texts, expected, k=k) >= 0.5


def intent_passed(expected: str, actual: str, error=None) -> bool:
    """
    意图通过判定：LLM 异常不得白送。

    旧实现里 classify_task 异常返回 'other'，而评测集有 3 条 other 用例，
    等于任何崩溃都自动得 25 分。
    """
    if error is not None:
        return False
    return actual == expected


async def eval_intent() -> EvalReport:
    """意图分类准确率（LLM 分类器）"""
    from agents.task_classification.task_classifier import TaskClassifier
    from config.model_provider import create_chat_model

    report = EvalReport("component_intent")
    classifier = TaskClassifier(create_chat_model(temperature=0))
    cases = load_evalset("intent")

    for case in cases:
        expected = case["expected_category"]
        t0 = time.time()
        error = None
        actual = None
        try:
            actual = await classifier.classify_task(case["input"])
        except Exception as e:
            error = e
        passed = intent_passed(expected, actual, error)
        elapsed = round(time.time() - t0, 2)
        report.add(case["id"], passed,
                   actual={"category": actual, "elapsed_s": elapsed,
                           "error": str(error) if error else None},
                   expected=expected,
                   detail=(f"输入={case['input'][:20]} 期望={expected} 实际={actual}"
                           f"{' ERROR=' + str(error) if error else ''} {elapsed}s"),
                   failure_type=("llm_error" if error
                                 else None if passed else "wrong_category"))
    return report


async def eval_appointment_extract() -> EvalReport:
    """预约信息抽取正确率（槽位级）"""
    from agents.appointment.input_parser import InputParser
    from langchain_core.chat_history import InMemoryChatMessageHistory
    from config.model_provider import create_chat_model

    report = EvalReport("component_appointment_extract")
    parser = InputParser(create_chat_model(temperature=0))
    cases = load_evalset("appointment_extract")

    for case in cases:
        expected = case["expected"]
        try:
            # parse_stream 是同步生成器，返回完整 raw 文本；再用 parse_data 解析
            history = InMemoryChatMessageHistory()
            gen = parser.parse_stream(case["input"], history)
            raw = ""
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                raw = stop.value or ""
            final = parser.parse_data(raw)
        except Exception as e:
            report.add(case["id"], False, actual=f"ERROR: {e}", expected=expected)
            continue

        # 逐槽位严格比对（未知/空视为不比较）
        checked, matched, detail = 0, 0, []
        wrong = []
        for key, exp_val in expected.items():
            if exp_val in (None, "", "未知"):
                continue
            checked += 1
            act_val = str(final.get(key, "")).strip()
            ok = strict_match(act_val, exp_val, field=key)
            if ok:
                matched += 1
            else:
                wrong.append(f"{key}:{act_val!r}≠{exp_val!r}")
            detail.append(f"{key}:{act_val!r}vs{exp_val!r}{'✓' if ok else '✗'}")

        # 信息不全用例（所有期望槽位都是"未知"）：验证 info_complete 为 False
        if checked == 0:
            info_complete = bool(final.get("info_complete"))
            passed = not info_complete
            report.add(case["id"], passed, score=1.0 if passed else 0.0,
                       actual=final, expected=expected,
                       detail=f"信息不全用例 info_complete={info_complete}（应为 False）",
                       failure_type=None if passed else "wrong_slot")
            continue

        score = matched / checked if checked else 0.0
        # 阈值从 0.5 提到 0.6：一半槽位对就能过太松
        passed = score >= 0.6
        report.add(case["id"], passed, score=score, actual=final, expected=expected,
                   detail="; ".join(detail),
                   failure_type=None if passed else "wrong_slot")
    return report


def self_contains(actual: str, expected: str) -> bool:
    """宽松包含匹配（'60' 匹配 '60分钟'，'明天15:00' 匹配 '明天下午3点' 的标准化结果）"""
    if not actual:
        return False
    a, e = actual.replace(" ", ""), str(expected).replace(" ", "")
    if a == e or a in e or e in a:
        return True
    # 数字包含（时长）
    import re
    a_nums = re.findall(r"\d+", a)
    e_nums = re.findall(r"\d+", e)
    if a_nums and e_nums and set(a_nums) & set(e_nums):
        return True
    return False


async def eval_rag_retrieval(backend: str = "prism") -> EvalReport:
    """
    RAG 检索质量（hit@k / MRR / NDCG / precision-recall）

    backend="prism"（默认）：走生产链路 KnowledgeRetriever（Prism MCP → 本地降级）
    backend="local"         ：只测本地 KnowledgeService（旧行为，用于对比）
    """
    report = EvalReport("component_rag_retrieval")
    if backend == "local":
        from services.knowledge_service import KnowledgeService
        svc = KnowledgeService()
        await svc.initialize()
        async def _search(q, k):
            return await svc.search(q, top_k=k)
    else:
        from agents.consultant.knowledge_retriever import KnowledgeRetriever
        svc = KnowledgeRetriever()
        await svc.initialize()
        async def _search(q, k):
            return await svc.search_knowledge(q, top_k=k)
    cases = load_evalset("rag_retrieval")

    for case in cases:
        expected = case["expected_keywords"]
        top_k = case.get("top_k", 3)
        try:
            docs = await _search(case["query"], top_k)
        except Exception as e:
            report.add(case["id"], False, actual=f"ERROR: {e}", expected=expected)
            continue

        texts = [d.get("content", "") for d in (docs or [])]
        hit = hit_at_k(texts, expected, k=top_k)
        rr = mrr(texts, expected)
        pr = precision_recall(texts, expected)
        ndcg = ndcg_at_k(texts, expected, k=top_k)
        # 严格判定：命中 + 排序质量（旧实现 hit>0 就过）
        passed = rag_passed(texts, expected, k=top_k)
        # 配置走 prism 却降级到本地 → 单独标注，避免"线上链路 100%"的假象
        source = getattr(svc, "last_source", "unknown")
        fallback = None
        if backend != "local" and source != "prism_mcp":
            fallback = f"retrieval_fallback（配置 prism，实际 {source}）"
        report.add(
            case["id"], passed,
            score=(hit + rr + pr["precision"] + pr["recall"] + ndcg) / 5,
            actual={"top_k_docs": len(texts), "hit@k": hit, "mrr": round(rr, 3),
                    "ndcg@k": round(ndcg, 3), "source": source,
                    "precision": round(pr["precision"], 3), "recall": round(pr["recall"], 3)},
            expected=expected,
            detail=(f"query={case['query'][:15]} hit@k={hit} ndcg={ndcg:.2f} "
                    f"source={source}"),
            failure_type=("retrieval_fallback" if fallback
                          else None if passed else "retrieval_low_score"),
        )
    return report


def merge_runs(reports: list) -> EvalReport:
    """
    合并多次运行：以第一次的报告为主体，填充 per_run 与均值。

    每个套件独立跑 N 轮，逐轮记录 pass_rate，最后给出
    mean_pass_rate（多轮均值）——单轮波动不再被当成真实水平。
    """
    if not reports:
        return None
    primary = reports[0]
    rates = [r.pass_rate for r in reports]
    for i, rate in enumerate(rates, 1):
        primary.add_run(i, rate)

    mean_rate = sum(rates) / len(rates)
    primary.mean_pass_rate = round(mean_rate, 4)
    primary.n_runs = len(rates)
    primary.meta["n_runs"] = len(rates)
    primary.meta["mean_pass_rate"] = round(mean_rate, 4)
    primary.meta["per_run_pass_rates"] = [round(x, 4) for x in rates]
    return primary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all",
                        choices=["all", "intent", "extract", "rag"])
    parser.add_argument("--rag-backend", default="prism", choices=["prism", "local"])
    parser.add_argument("--runs", type=int, default=1,
                        help="每个套件重复运行次数（逐轮记录 pass_rate 并取均值）")
    args = parser.parse_args()

    n_runs = max(1, args.runs)

    suites = []
    if args.suite in ("all", "intent"):
        suites.append(("intent", eval_intent))
    if args.suite in ("all", "extract"):
        suites.append(("extract", eval_appointment_extract))
    if args.suite in ("all", "rag"):
        suites.append(("rag", lambda: eval_rag_retrieval(args.rag_backend)))

    reports = []
    for name, fn in suites:
        print(f"\n▶ 运行 {name} 评估（{n_runs} 轮）...")
        runs = []
        for i in range(n_runs):
            if n_runs > 1:
                print(f"  — 第 {i + 1}/{n_runs} 轮")
            runs.append(await fn())
        report = merge_runs(runs)
        report.print_summary()
        if n_runs > 1:
            print(f"  多轮均值: {report.mean_pass_rate:.1%}  "
                  f"逐轮: {report.meta['per_run_pass_rates']}")
        report.save()
        reports.append(report)

    # 汇总
    print("\n" + "=" * 60)
    print("组件级评估汇总")
    print("=" * 60)
    for r in reports:
        extra = f" | {r.n_runs} 轮均值 {r.mean_pass_rate:.1%}" if r.n_runs > 1 else ""
        print(f"  {r.suite_name}: {r.passed}/{r.total} ({r.pass_rate:.1%}){extra}")
    overall = sum(r.passed for r in reports) / max(1, sum(r.total for r in reports))
    print(f"  总通过率: {overall:.1%}")
    return 0 if overall >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
