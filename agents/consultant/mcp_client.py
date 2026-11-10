"""
Prism RAG MCP 客户端 — InsurMate 侧通过 MCP 协议调用 Prism 知识库

架构说明（面试可讲）：
- Prism MCP Server（Prism/mcp_server/prism_mcp_server.py）把 Prism RAG 暴露为 MCP tools
- 本客户端用 MCP stdio 传输启动该 Server 子进程，通过 MCP 协议调用 tool
- 咨询 Agent 的检索环节优先走 Prism（MCP），失败时降级到本地 FAISS

用法：
    client = PrismMCPClient()
    answer = await client.ask("重疾险保障范围")
    results = await client.search("百万医疗免赔额")
"""

import os
import json
import asyncio
from typing import Optional, Dict, Any, List

DEFAULT_MCP_SCRIPT = os.getenv(
    "PRISM_MCP_SCRIPT",
    r"E:\Projects\Prism\Prism\mcp_server\prism_mcp_server.py",
)


class PrismMCPClient:
    """
    通过 MCP stdio 传输调用 Prism RAG MCP Server。

    每次调用启动一个短生命周期会话（MCP session），适合低频咨询场景；
    高频场景可改成常驻 session（后续扩展点）。
    """

    def __init__(self, mcp_script: str = DEFAULT_MCP_SCRIPT,
                 python_exe: Optional[str] = None,
                 timeout: float = 90.0):
        self.mcp_script = mcp_script
        self.python_exe = python_exe or os.getenv("PRISM_MCP_PYTHON") or self._default_python()
        self.timeout = timeout

    @staticmethod
    def _default_python() -> str:
        """优先用当前解释器（含 mcp 包），否则回退系统 python。"""
        import sys
        return sys.executable

    def is_available(self) -> bool:
        """MCP server 脚本是否存在（不检查 Prism 服务连通性）。"""
        return os.path.isfile(self.mcp_script)

    async def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """建立一个 MCP stdio 会话并调用指定 tool，返回文本结果。"""
        if not self.is_available():
            raise RuntimeError(f"Prism MCP Server 脚本不存在: {self.mcp_script}")

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server_params = StdioServerParameters(
            command=self.python_exe,
            args=[self.mcp_script],
            env={**os.environ},
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                # MCP CallToolResult.content 是 list[TextContent|...]
                parts: List[str] = []
                for item in getattr(result, "content", []) or []:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(text)
                return "\n".join(parts)

    async def search(self, query: str, knowledge_base_ids: Optional[str] = None,
                     top_k: int = 5, mode: str = "normal",
                     rewrite_query: bool = False, use_raptor: bool = False,
                     use_reasoning: bool = False) -> Dict[str, Any]:
        """
        MCP 检索：返回 {count, results, mode, rewritten_query, intent, rounds, final_answer}

        能力矩阵（透传给 Prism /api/search/stream）：
          mode="normal"  普通单轮 RAG（默认）
          mode="agent"   Agentic RAG 多轮反思（最多5轮，更慢）
          rewrite_query  大模型改写查询（两种模式都生效）
          use_raptor     RAPTOR 分层检索
          use_reasoning  深度思考（更准但明显更慢）
        """
        args = {
            "query": query,
            "top_k": top_k,
            "mode": mode,
            "rewrite_query": rewrite_query,
            "use_raptor": use_raptor,
            "use_reasoning": use_reasoning,
        }
        if knowledge_base_ids:
            args["knowledge_base_ids"] = knowledge_base_ids
        # agentic / 深度思考耗时显著增加，放宽超时
        timeout = self.timeout * (3 if (mode == "agent" or use_reasoning) else 1)
        raw = await asyncio.wait_for(self._call_tool("prism_search", args), timeout=timeout)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"count": 0, "results": [], "raw": raw}

    async def search_simple(self, query: str, knowledge_base_ids: Optional[str] = None,
                            top_k: int = 5) -> Dict[str, Any]:
        """MCP 非流式检索（普通 RAG 精简版，作降级/对比用）"""
        args = {"query": query, "top_k": top_k}
        if knowledge_base_ids:
            args["knowledge_base_ids"] = knowledge_base_ids
        raw = await asyncio.wait_for(self._call_tool("prism_search_simple", args),
                                     timeout=self.timeout)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"count": 0, "results": [], "raw": raw}

    async def ask(self, query: str, knowledge_base_ids: Optional[str] = None) -> Dict[str, Any]:
        """MCP 问答：返回 {answer, references:[...], elapsed_ms}"""
        args = {"query": query}
        if knowledge_base_ids:
            args["knowledge_base_ids"] = knowledge_base_ids
        raw = await asyncio.wait_for(self._call_tool("prism_ask", args), timeout=self.timeout)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"answer": raw, "references": []}

    async def health(self) -> Dict[str, Any]:
        """健康检查：MCP 会话 + Prism 登录状态"""
        try:
            raw = await asyncio.wait_for(self._call_tool("prism_health", {}), timeout=30.0)
            return json.loads(raw)
        except Exception as e:
            return {"status": "error", "error": str(e)}
