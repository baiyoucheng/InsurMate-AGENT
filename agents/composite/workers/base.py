"""
WorkerSubAgent 基类 —— 跨域编排中的只读并行子 Agent 契约

设计约束（面试可讲）：
1. 独立上下文：不持有 SharedState，不参与状态机
2. 只读：不写数据库、不下单、不改业务状态
3. 只回传摘要/结构化结果：主链路看不到子 Agent 的中间过程
4. 可单独开关：供消融实验（composite_workers.<name>）
"""

from typing import Any, Dict


class WorkerSubAgent:
    """只读并行子 Agent 基类"""

    # 子类必须覆盖：knowledge / technician / memory / history
    name: str = "base"
    # 子类可覆盖：是否使用 LLM（用于成本控制）
    uses_llm: bool = False

    async def run(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行一次只读检索，返回结构化摘要。

        Args:
            query: 用户原始输入
            ctx:   ��行上下文（session_id / user_id 等），不共享可变状态

        Returns:
            dict，至少包含 {"count": int}，失败时返回 {"count": 0, "error": str}
        """
        raise NotImplementedError

    # ---------------- 开关 ----------------

    def is_enabled(self) -> bool:
        """是否启用（供消融实验逐个子 Agent 关闭）"""
        try:
            from config.runtime_config import runtime_config
            return runtime_config.is_worker_enabled(self.name)
        except Exception:
            return True

    def status(self) -> str:
        return "enabled" if self.is_enabled() else "disabled"
