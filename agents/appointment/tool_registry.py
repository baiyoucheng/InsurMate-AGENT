"""
工具注册表 — Host 侧按 name 精确路由外部工具

架构说明（面试可讲）：
- 注册表是编排层的数据结构（name → 工具对象），不是 MCP Host 本身。
- 本项目的两个外部 MCP 能力都注册在这里：
    get_current_weather  → 改造后的 WeatherMCPTool（记在 appointment_processor）
    prism_search         → 本文件封装的 PrismSearchTool（内部走 PrismMCPClient）
- 其余预约本地逻辑（更新槽位/追问/转分类/兜底）**不注册**：它们是已实现程序，
  不需要跨系统、不需要 MCP 传输层，注册进来只会增加协议跳转与评估噪音。
- 用法：confirmation intent 分发时按 name 精确查表，取到工具对象再执行；
  查不到的 name 返回 None（防御性丢弃的依据）。
"""

from typing import Dict, Optional, Type, Literal
from pydantic import BaseModel, ConfigDict, Field
from langchain_core.tools import BaseTool
from config.runtime_config import runtime_config


class PrismSearchInput(BaseModel):
    """prism_search 的参数 schema（显式声明，供模型与框架双重校验）

    - query / top_k / mode 三项必填、无默认值（模型自己决定，框架做 Pydantic 校验）
    - use_raptor / use_reasoning 选填，默认 false
    - rewrite_query / knowledge_base_ids 不在 schema 内：由框架从运行时配置注入，不让模型控制
    - extra="forbid"：模型瞎编 schema 之外的参数 → 校验失败 → 走 fallback
    """
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="检索 query，例如「重疾险 保险责任 产品信息」（框架会用槽位 project 覆盖）")
    top_k: int = Field(ge=1, le=20, description="最终返回给 Agent 的结果条数上限（必填，1~20；出口数量，不是知识库只取前 K 个）")
    mode: Literal["normal", "agent"] = Field(description="normal=常见保险责任/产品信息；agent=复杂/细节问题，开启 Agentic RAG（更慢更准）")
    use_raptor: bool = Field(default=False, description="是否启用 RAPTOR 分层检索")
    use_reasoning: bool = Field(default=False, description="是否启用深度思考")


class PrismSearchTool(BaseTool):
    """prism_search — 检索外部 Prism 知识库（MCP 能力，注册表内）"""

    name: str = "prism_search"
    description: str = (
        "检索保险产品与条款知识库。仅在想给用户提供保险责任/产品信息依据时调用；"
        "不要在用户只是确认预约、改期、追问槽位时调用。"
    )
    args_schema: Type[BaseModel] = PrismSearchInput

    def __init__(self, client=None, config=None, **kwargs):
        super().__init__(**kwargs)
        # 默认 client 延迟到模块级 _build_client（可被测试替换为 Fake）
        self._client = client
        self._config = config

    def _ensure_client(self):
        if self._client is None:
            from agents.consultant.mcp_client import PrismMCPClient
            self._client = PrismMCPClient()
        return self._client

    def _ensure_config(self):
        if self._config is None:
            self._config = runtime_config.get_rag()
        return self._config

    async def _arun(self, query: str, top_k: int, mode: str,
                    use_raptor: bool = False, use_reasoning: bool = False) -> str:
        """调用 Prism 检索，返回精简 JSON 字符串（结构化、可判成败）

        rewrite_query / knowledge_base_ids 由运行时配置注入，模型不控制。
        """
        cfg = self._ensure_config()
        kb_ids = cfg.get("kb_ids")
        try:
            result = await self._ensure_client().search(
                query=query,
                knowledge_base_ids=kb_ids,
                top_k=top_k,
                mode=mode,
                rewrite_query=bool(cfg.get("rewrite_query", False)),
                use_raptor=bool(use_raptor or cfg.get("use_raptor", False)),
                use_reasoning=bool(use_reasoning or cfg.get("use_reasoning", False)),
            )
        except Exception as e:
            return _result_payload({"status": "fallback", "reason": str(e)})

        # Prism 返回 {query, mode, ..., count, results:[{title, content, score, kb_id}], final_answer}
        count = int(result.get("count", 0))
        if count <= 0:
            return _result_payload({"status": "fallback", "reason": "no_result", "count": 0, "results": []})

        results = []
        for item in (result.get("results") or [])[:top_k]:
            results.append({
                "title": item.get("title", ""),
                "content": _truncate(item.get("content", ""), 500),
                "score": float(item.get("score", 0) or 0),
                "kb_id": item.get("kb_id"),
            })
        return _result_payload({"status": "ok", "count": count, "results": results})

    def _run(self, *args, **kwargs) -> str:
        raise NotImplementedError("PrismSearchTool 只支持异步调用 _arun")


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _result_payload(data: Dict) -> str:
    import json
    return json.dumps(data, ensure_ascii=False)


class ToolRegistry:
    """name → 工具对象 的注册表（本 Host 侧唯一的按名路由入口）"""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def names(self) -> list:
        return list(self._tools.keys())

    def all_tools(self) -> list:
        """返回已注册的工具对象列表（供 llm.bind_tools 下发 tools schema）"""
        return list(self._tools.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools