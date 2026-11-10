"""
评估公共工具：加载评测集、计算指标、报告输出

参考笔记 11 章：EDD（评估驱动开发）——先定义"怎么算成功"，再用可量化、可重复的评估驱动改动。
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime

EVALSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evalsets")


def load_evalset(name: str) -> List[Dict[str, Any]]:
    """加载 JSONL 评测集（name 为文件名不含扩展名）"""
    path = os.path.join(EVALSET_DIR, f"{name}.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"评测集不存在: {path}")
    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} 第 {line_no} 行 JSON 解析失败: {e}")
    return items


# ---------------- 指标计算 ----------------

def accuracy(correct: int, total: int) -> float:
    """准确率"""
    return correct / total if total else 0.0


def hit_at_k(retrieved_keywords: List[str], expected: List[str], k: int = 3) -> float:
    """
    检索命中率（简化版 hit@k）：expected 中至少一个出现在前 k 条结果的文本里。
    """
    if not expected:
        return 0.0
    topk_text = " ".join(retrieved_keywords[:k])
    hits = sum(1 for kw in expected if kw in topk_text)
    return 1.0 if hits > 0 else 0.0


def mrr(retrieved_list: List[str], expected: List[str]) -> float:
    """
    MRR（Mean Reciprocal Rank）：第一个命中位置的倒数。
    retrieved_list 是每条结果的文本，expected 是期望关键词。
    """
    if not expected:
        return 0.0
    for idx, text in enumerate(retrieved_list, 1):
        if any(kw in text for kw in expected):
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_list: List[str], expected: List[str], k: int = 3) -> float:
    """
    NDCG@k（归一化折损累计增益）。

    相关性用关键词命中判定：命中记 1，未命中记 0。
    DCG = sum(rel_i / log2(i+1))；IDCG 为理想排序下的 DCG。
    """
    if not expected or not retrieved_list:
        return 0.0
    import math

    def rel(text):
        return 1.0 if any(kw in (text or "") for kw in expected) else 0.0

    gains = [rel(t) for t in retrieved_list[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_recall(retrieved_list: List[str], expected: List[str]) -> Dict[str, float]:
    """精确率/召回率（按关键词命中估算）"""
    if not expected:
        return {"precision": 0.0, "recall": 0.0}
    hit_expected = sum(1 for kw in expected if any(kw in t for t in retrieved_list))
    hit_retrieved = sum(1 for t in retrieved_list if any(kw in t for kw in expected))
    return {
        "precision": hit_retrieved / len(retrieved_list) if retrieved_list else 0.0,
        "recall": hit_expected / len(expected),
    }


# ---------------- 报告输出 ----------------

class EvalReport:
    """评估报告：收集用例结果，输出结构化 JSON + 控制台摘要

    可追溯性（对齐 Agent 评测笔记 11.2.3.1）：
    报告记录 run_id / git_sha / 模型 / RAG 配置 / 数据版本，
    缺失这些信息时「分数提高」无法归因（是改了代码还是换了模型？）。
    """

    def __init__(self, suite_name: str, n_runs: int = 1,
                 evalset_name: str = "", evalset_count: int = 0):
        self.suite_name = suite_name
        self.results: List[Dict[str, Any]] = []
        self.started_at = datetime.now().isoformat()
        self.n_runs = n_runs
        self.per_run: List[Dict[str, Any]] = []
        self.mean_pass_rate: Optional[float] = None
        self.meta = self._collect_meta(evalset_name, evalset_count)

    @staticmethod
    def _git_sha() -> str:
        try:
            import subprocess
            out = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=3,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            )
            return out.stdout.strip() or "unknown"
        except Exception:
            return "unknown"

    def _collect_meta(self, evalset_name: str, evalset_count: int) -> Dict[str, Any]:
        import uuid
        meta = {
            "run_id": uuid.uuid4().hex[:12],
            "git_sha": self._git_sha(),
            "chat_model": os.getenv("LLM_MODEL", "unknown"),
            "embedding_model": os.getenv("EMBEDDING_MODEL", "unknown"),
            "n_runs": self.n_runs,
            "evalset_name": evalset_name,
            "evalset_count": evalset_count,
            "rag_config": {},
            "started_at": self.started_at,
        }
        try:
            from config.runtime_config import runtime_config
            meta["rag_config"] = runtime_config.get_rag()
        except Exception:
            pass
        return meta

    def add_run(self, run_index: int, pass_rate: float):
        """记录一次完整运行的通过率（供多轮平均）"""
        self.per_run.append({"run": run_index, "pass_rate": round(pass_rate, 4)})

    def _latency_stats(self) -> Dict[str, Any]:
        """从用例 actual.elapsed_s 聚合 P50/P95/Max"""
        vals = []
        for r in self.results:
            actual = r.get("actual")
            if isinstance(actual, dict):
                v = actual.get("elapsed_s")
                if isinstance(v, (int, float)):
                    vals.append(float(v))
        if not vals:
            return {}
        vals.sort()
        def pct(p):
            idx = min(len(vals) - 1, int(len(vals) * p))
            return round(vals[idx], 2)
        return {"p50": pct(0.5), "p95": pct(0.95), "max": round(vals[-1], 2),
                "samples": len(vals)}

    def _failure_types(self) -> Dict[str, int]:
        """失败类型分布（来自 detail/failure_type）"""
        counts: Dict[str, int] = {}
        for r in self.results:
            if r.get("passed"):
                continue
            ft = r.get("failure_type") or "unknown"
            counts[ft] = counts.get(ft, 0) + 1
        return counts

    def add(self, case_id: str, passed: bool, score: float = None,
            actual: Any = None, expected: Any = None, detail: str = "",
            failure_type: str = None):
        self.results.append({
            "case_id": case_id,
            "passed": passed,
            "score": score if score is not None else (1.0 if passed else 0.0),
            "actual": actual,
            "expected": expected,
            "detail": detail,
            "failure_type": failure_type,
        })

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r["passed"])

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        return accuracy(self.passed, self.total)

    @property
    def avg_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r["score"] for r in self.results) / len(self.results)

    def to_dict(self) -> Dict[str, Any]:
        latency = self._latency_stats()
        return {
            "suite": self.suite_name,
            "started_at": self.started_at,
            "finished_at": datetime.now().isoformat(),
            "total": self.total,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "mean_pass_rate": self.mean_pass_rate,
            "avg_score": round(self.avg_score, 4),
            "meta": self.meta,
            "latency_ms": latency,
            "failure_types": self._failure_types(),
            "per_run": self.per_run,
            "results": self.results,
        }

    def print_summary(self):
        print(f"\n{'='*60}")
        print(f"评估套件: {self.suite_name}")
        print(f"{'='*60}")
        for r in self.results:
            mark = "✅" if r["passed"] else "❌"
            print(f"{mark} {r['case_id']}: score={r['score']:.2f} {r['detail']}")
        print(f"{'-'*60}")
        print(f"通过: {self.passed}/{self.total} | 通过率: {self.pass_rate:.1%} | 平均分: {self.avg_score:.2f}")
        print(f"{'='*60}\n")

    def save(self, output_dir: str = None) -> str:
        """保存报告为 JSON（供发布闸门读取）"""
        output_dir = output_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_reports"
        )
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{self.suite_name}_{datetime.now():%Y%m%d_%H%M%S}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"📄 报告已保存: {path}")
        return path
