"""
CompositeOrchestrator —— 跨域任务编排器

在主调度器下，把一个"同时问知识 + 要预约"的复合任务拆给 4 个只读子 Agent 并行执行，
再合并成结构化结果交还主链路。

与 ClaudeCode SubAgent（中心化星型）对齐：
- 主链路（Host）是唯一枢纽
- 4 个子 Agent 之间不通信
- 子 Agent 只回传摘要/结构化结果，不暴露中间过程
- 子 Agent 只读，写操作（下单）永远由主链路在用户确认后执行

为什么不做成自治 Agent：
- 现有 Agent 是全局单例 + 共享 SharedState + 同步阻塞 SQLAlchemy，
  并行 fork 会造成状态互踩、脏槽位、重复写排班
- 只读子 Agent 规避了上述全部风险，同时仍保留"并行编排 + 摘要回传"的架构价值
"""

import asyncio
import time
from typing import Any, Dict, List


class CompositeOrchestrator:
    """跨域任务编排器（只读并行）"""

    def __init__(self, llm=None, knowledge_retriever=None,
                 technician_service=None, appointment_service=None,
                 memory_service=None, technician_finder=None):
        from .workers.knowledge_worker import KnowledgeWorkerSubAgent
        from .workers.technician_worker import TechnicianWorkerSubAgent
        from .workers.memory_worker import MemoryWorkerSubAgent
        from .workers.history_worker import HistoryWorkerSubAgent

        self.workers: List = [
            KnowledgeWorkerSubAgent(knowledge_retriever=knowledge_retriever, llm=llm),
            TechnicianWorkerSubAgent(
                technician_service=technician_service,
                appointment_service=appointment_service,
                technician_finder=technician_finder,
            ),
            MemoryWorkerSubAgent(memory_service=memory_service),
            HistoryWorkerSubAgent(memory_service=memory_service),
        ]
        self.llm = llm

    async def run(self, query: str, session_id: str,
                  user_id: str = "default_user") -> Dict[str, Any]:
        """
        并行 fork 已启用的子 Agent，合并结果。

        单点失败不影响其他（return_exceptions=True）。
        """
        started = time.time()
        ctx = {"session_id": session_id, "user_id": user_id}

        enabled = [w for w in self.workers if w.is_enabled()]
        status = {w.name: ("enabled" if w.is_enabled() else "disabled")
                  for w in self.workers}

        if not enabled:
            return {
                "knowledge": None, "technicians": None, "memories": None,
                "history": None, "sources": [], "worker_status": status,
                "elapsed_ms": 0,
            }

        results = await asyncio.gather(
            *[w.run(query, ctx) for w in enabled],
            return_exceptions=True,
        )

        merged: Dict[str, Any] = {
            "knowledge": None, "technicians": None, "memories": None, "history": None,
        }
        sources = []
        for worker, res in zip(enabled, results):
            if isinstance(res, Exception):
                status[worker.name] = f"error: {res}"
                continue
            status[worker.name] = "ok"
            if worker.name == "knowledge":
                merged["knowledge"] = res
                if res.get("count"):
                    sources.append(res.get("source", "knowledge"))
            elif worker.name == "technician":
                merged["technicians"] = res
                if res.get("count"):
                    sources.append("technician")
            elif worker.name == "memory":
                merged["memories"] = res
                if res.get("count"):
                    sources.append("memory")
            elif worker.name == "history":
                merged["history"] = res
                if res.get("count"):
                    sources.append("history")

        merged["sources"] = sources
        merged["worker_status"] = status
        merged["elapsed_ms"] = int((time.time() - started) * 1000)
        return merged

    def build_reply(self, merged: Dict[str, Any]) -> str:
        """
        把合并结果组织成对用户的回复（知识答案 + 顾问资料 + 顾问档期）。

        只输出结论，不暴露子 Agent 的中间过程。
        """
        NL = "\n"
        parts = []

        knowledge = merged.get("knowledge") or {}
        if knowledge.get("summary"):
            parts.append(knowledge["summary"])

        techs = (merged.get("technicians") or {}).get("candidates") or []
        if techs:
            named = (merged.get("technicians") or {}).get("named")

            if named:
                # 用户点名了顾问 → 直接给资料 + 档期，不要再"推荐"
                for t in techs[:2]:
                    lines = [f"{t.get('name', '')}顾问：{self._short_strength(t.get('strength'), 40)}"]
                    slots = t.get("slots") or []
                    if slots:
                        busy = "、".join(
                            f"{s.get('start', '')[5:16]}–{s.get('end', '')[11:16]}"
                            for s in slots[:3] if s.get("start")
                        )
                        lines.append(f"近期已排：{busy}" if busy else "近期暂无排班")
                    else:
                        lines.append("近期暂无已排档期")
                    parts.append("（" + "；".join(lines) + "）" if len(lines) > 1 else lines[0])
            else:
                names = "、".join(
                    f"{t.get('name', '')}（{self._short_strength(t.get('strength'))}）"
                    for t in techs[:2]
                )
                parts.append(f"根据您的需求，推荐顾问：{names}。需要我帮您预约吗？")

        return (NL + NL).join(parts) if parts else ""

    @staticmethod
    def _short_strength(strength, limit: int = 20) -> str:
        """
        截断顾问专长，且不在标点处留下半句。

        旧实现直接 `strength[:20]`，会把「…擅长重疾险与寿险规划，10年从业经验」
        截成「…擅长重疾险与寿险规划，」——末尾挂一个逗号，看起来像半句话断了。
        """
        text = (strength or "").strip()
        if len(text) <= limit:
            return text
        cut = text[:limit]
        # 从后往前找标点，截到最后一个完整短句
        for sep in ("，", "、", "；", "。"):
            idx = cut.rfind(sep)
            if idx >= limit // 2:
                return cut[:idx]
        return cut
