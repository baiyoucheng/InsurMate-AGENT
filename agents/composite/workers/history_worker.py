"""会话历史子 Agent —— 只读读取当前会话账本"""

from typing import Any, Dict
from .base import WorkerSubAgent


class HistoryWorkerSubAgent(WorkerSubAgent):
    """
    会话历史子 Agent（纯结构化，不用 LLM）。

    用于跨轮指代消解：用户说"就刚才那个"、"改成后天"时，
    主链路需要知道上一轮说了什么。
    """

    name = "history"
    uses_llm = False

    def __init__(self, memory_service, limit: int = 6):
        self.memory_service = memory_service
        self.limit = limit

    async def run(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        import asyncio
        try:
            session_id = ctx.get("session_id", "default")
            msgs = await asyncio.to_thread(
                self.memory_service.get_history, session_id, self.limit
            )
            msgs = msgs or []
            recent = [
                {
                    "role": m.get("role", ""),
                    "content": (m.get("content") or "")[:300],
                    "agent": m.get("agent"),
                }
                for m in msgs
            ]
            return {
                "worker": self.name,
                "count": len(recent),
                "recent": recent,
            }
        except Exception as e:
            return {"worker": self.name, "count": 0, "recent": [], "error": str(e)}
