"""长期记忆子 Agent —— 只读召回用户跨会话记忆"""

from typing import Any, Dict
from .base import WorkerSubAgent


class MemoryWorkerSubAgent(WorkerSubAgent):
    """长期记忆子 Agent（纯结构化，不用 LLM）"""

    name = "memory"
    uses_llm = False

    def __init__(self, memory_service, limit: int = 5):
        self.memory_service = memory_service
        self.limit = limit

    async def run(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        import asyncio
        try:
            user_id = ctx.get("user_id", "default_user")
            rows = await asyncio.to_thread(
                self.memory_service.memory.recall, user_id, query or "", self.limit
            )
            rows = rows or []
            memories = [
                {
                    "type": r.get("memory_type", ""),
                    "name": r.get("name", ""),
                    "description": r.get("description", ""),
                    "importance": r.get("importance", 1),
                }
                for r in rows
            ]
            summary = await asyncio.to_thread(
                self.memory_service.recall_for_prompt, user_id, query or "", self.limit
            )
            return {
                "worker": self.name,
                "count": len(memories),
                "memories": memories,
                "summary": summary or "",
            }
        except Exception as e:
            return {"worker": self.name, "count": 0, "memories": [], "error": str(e)}
