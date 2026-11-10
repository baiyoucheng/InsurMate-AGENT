"""顾问子 Agent —— 只读并行查顾问资料（technicians）与档期（schedules）"""

from typing import Any, Dict
from .base import WorkerSubAgent


class TechnicianWorkerSubAgent(WorkerSubAgent):
    """
    顾问子 Agent（纯结构化，不用 LLM）。

    覆盖两个数据源：
    1. **顾问资料**（technicians 表）：姓名 / 性别 / 专长 —— 回答"他擅长什么"
    2. **顾问档期**（schedules 表）：忙闲时段 —— 回答"他这周有空吗"

    用户点名了顾问时优先按名字取，不再做相似度筛选（"张伟擅长什么"不该
    因为 embedding 排序把别人排前面）。
    """

    name = "technician"
    uses_llm = False

    def __init__(self, technician_service, appointment_service=None,
                 technician_finder=None, top_n: int = 3):
        self.technician_service = technician_service
        self.appointment_service = appointment_service
        self.technician_finder = technician_finder
        self.top_n = top_n

    async def run(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        import asyncio
        try:
            all_techs = await asyncio.to_thread(self.technician_service.get_all_technicians)
            all_techs = all_techs or []

            # 用户点名了顾问 → 精确取那一位；否则按问题内容筛选
            named = await self._resolve_named(query, all_techs)
            filtered = named if named else await self._filter_by_relevance(query, all_techs)

            candidates = []
            for tech in filtered[: self.top_n]:
                candidates.append({
                    "id": tech.get("id"),
                    "name": tech.get("name", ""),
                    "gender": tech.get("gender", ""),
                    "strength": tech.get("strength", ""),
                    "slots": await self._get_slots(tech.get("id")),
                })

            return {
                "worker": self.name,
                "count": len(candidates),
                "candidates": candidates,
                "total_technicians": len(all_techs),
                "named": bool(named),
            }
        except Exception as e:
            return {"worker": self.name, "count": 0, "candidates": [], "error": str(e)}

    async def _resolve_named(self, query: str, all_techs: list) -> list:
        """问题里点名的顾问（含只提姓氏）"""
        text = query or ""
        hits = [t for t in all_techs if t.get("name") and t["name"] in text]
        if hits:
            return hits
        # "张顾问"这种只提姓
        for t in all_techs:
            surname = (t.get("name") or "")[:1]
            if surname and f"{surname}顾问" in text:
                hits.append(t)
        return hits

    async def _filter_by_relevance(self, query: str, all_techs: list) -> list:
        """按专长相关性排序（复用 TechnicianFinder 的 embedding/关键词匹配）"""
        if not all_techs:
            return []
        if self.technician_finder is None:
            return all_techs
        try:
            import asyncio
            return await asyncio.to_thread(
                self.technician_finder.filter_technicians_by_preference, all_techs, query
            )
        except Exception:
            return all_techs

    async def _get_slots(self, technician_id) -> list:
        """查顾问近期档期（若无服务或失败则返回空）"""
        if self.appointment_service is None or technician_id is None:
            return []
        try:
            import asyncio
            from datetime import datetime, timedelta
            today = datetime.now().date()
            schedules = await asyncio.to_thread(
                self.appointment_service.get_technician_schedules, technician_id, today
            )
            busy = [
                {
                    "start": str(s.get("start_time", "")),
                    "end": str(s.get("end_time", "")),
                }
                for s in (schedules or [])
                if s.get("status") == "busy"
            ]
            return busy[:3]
        except Exception:
            return []
