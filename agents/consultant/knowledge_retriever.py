"""
知识检索器

负责从知识库中检索相关信息

检索策略（面试可讲）：
1. 优先走 Prism RAG（MCP 协议调用独立 RAG 服务，混合检索 + 重排，质量更高）
2. Prism 不可用时降级到本地 FAISS 知识库（保证可用性）
"""

import os
from typing import List, Dict, Any
from services.knowledge_service import KnowledgeService

# Prism 返回的相关度下限。
# Prism 的 score 是 RRF/归一化后的极小值，实测分布：
#   真正相关 ≈ 0.26 ~ 0.48（重疾险/条款类问题）
#   同领域但不回答 ≈ 0.03 ~ 0.12（问"医疗险免赔额"却回"理赔案件分类"）
#   纯噪声 ≈ 0.0001 ~ 0.001
# 本地 FAISS 是余弦相似度（真相关 ≈ 0.44 ~ 0.77），尺度不同，故阈值只作用于 Prism。
# 取 0.2 把"同领域但不回答"也判为无结果，交给已人工校对的本地知识库兜底。
PRISM_MIN_SCORE = float(os.getenv("PRISM_MIN_SCORE", "0.2"))


class KnowledgeRetriever:
    """知识检索器（Prism MCP 优先 + 本地 FAISS 降级）"""
    
    def __init__(self, use_prism: bool = None):
        self.knowledge_service = KnowledgeService()
        self.kb_initialized = False
        # 默认开启 Prism（可用 PRISM_ENABLED=false 关闭，便于离线测试）
        if use_prism is None:
            self.use_prism = os.getenv("PRISM_ENABLED", "true").lower() != "false"
        else:
            self.use_prism = use_prism
        self._prism_client = None
        # 最近一次检索的来源与命中数（供前端/日志展示）
        self.last_source = "none"
        self.last_count = 0
        self.last_mode = "normal"      # normal / agent
        self.last_rounds = 0           # agentic 模式下的检索轮次
    
    @property
    def prism_client(self):
        """懒加载 Prism MCP 客户端"""
        if self._prism_client is None:
            from .mcp_client import PrismMCPClient
            self._prism_client = PrismMCPClient()
        return self._prism_client
    
    async def initialize(self):
        """初始化知识库服务"""
        if not self.kb_initialized:
            await self.knowledge_service.initialize()
            self.kb_initialized = True
            print("✅ 咨询模块知识库服务已初始化")
    
    @staticmethod
    def _rag_config() -> dict:
        """读取运行时检索配置（前端可动态修改，无需重启）"""
        try:
            from config.runtime_config import runtime_config
            return runtime_config.get_rag()
        except Exception:
            return {
                "mode": "normal", "rewrite_query": False, "use_raptor": False,
                "use_reasoning": False, "agentic_on_complex": True,
                "kb_ids": os.getenv("PRISM_DEFAULT_KB_IDS", "3"),
            }

    async def search_knowledge(self, query: str, top_k: int = 3,
                               mode: str = None, rewrite_query: bool = None,
                               use_raptor: bool = None, use_reasoning: bool = None,
                               knowledge_base_ids: str = None) -> List[Dict[str, Any]]:
        """
        搜索相关知识（Prism 优先，失败降级本地 FAISS）

        参数为 None 时使用运行时配置（前端可改，见 /api/system/rag-config）。
        """
        cfg = self._rag_config()

        # 1) 优先：Prism RAG via MCP
        if self.use_prism:
            prism_docs = await self._search_prism(
                query, top_k,
                mode=mode or cfg["mode"],
                rewrite_query=cfg["rewrite_query"] if rewrite_query is None else rewrite_query,
                use_raptor=cfg["use_raptor"] if use_raptor is None else use_raptor,
                use_reasoning=cfg["use_reasoning"] if use_reasoning is None else use_reasoning,
                knowledge_base_ids=knowledge_base_ids or cfg["kb_ids"],
            )
            if prism_docs:
                # 相关性下限过滤：Prism 即使命中知识库，也可能只回低分噪声
                # （实测问"年金险"时 5 条全是 0.0003）。若过滤后为空，说明等价于
                # "没检索到"，必须继续走下面的本地降级，否则会把噪声当答案。
                relevant = [d for d in prism_docs
                            if float(d.get("score") or 0) >= PRISM_MIN_SCORE]
                if relevant:
                    self.last_source = "prism_mcp"
                    self.last_count = len(relevant)
                    self._log_search_results(query, relevant, source="Prism-RAG")
                    return relevant
                print(f"⚠️ Prism 命中 {len(prism_docs)} 条但相关度均低于 "
                      f"{PRISM_MIN_SCORE}（最高 {max(float(d.get('score') or 0) for d in prism_docs):.4f}），"
                      f"降级到本地知识库")
        
        # 2) 降级：本地 FAISS（含向量/关键词模式区分）
        if not self.kb_initialized:
            await self.initialize()
        relevant_docs = await self.knowledge_service.search(query, top_k=top_k)
        mode_used = getattr(self.knowledge_service, "last_search_mode", "vector")
        self.last_source = "local_faiss" if mode_used == "vector" else "local_keyword"
        self.last_count = len(relevant_docs or [])
        self.last_mode = "normal"
        self.last_rounds = 0
        self._log_search_results(query, relevant_docs or [], source="Local-FAISS")
        return relevant_docs or []
    
    async def _search_prism(self, query: str, top_k: int,
                            mode: str = "normal", rewrite_query: bool = False,
                            use_raptor: bool = False, use_reasoning: bool = False,
                            knowledge_base_ids: str = None) -> List[Dict[str, Any]]:
        """通过 MCP 调 Prism 检索，失败返回空列表（触发降级）"""
        try:
            # 快速探测：Prism HTTP 服务不通就别花代价启动 MCP 子进程
            if not await self._prism_reachable():
                return []
            if not self.prism_client.is_available():
                return []
            result = await self.prism_client.search(
                query, knowledge_base_ids=knowledge_base_ids, top_k=top_k,
                mode=mode, rewrite_query=rewrite_query,
                use_raptor=use_raptor, use_reasoning=use_reasoning,
            )
            # 记录本次实际使用的模式与轮次（供前端展示）
            self.last_mode = result.get("mode", mode)
            self.last_rounds = result.get("rounds", 0)
            docs = []
            for item in result.get("results", []):
                docs.append({
                    "content": item.get("content", ""),
                    "category": "prism",
                    "score": item.get("score", 0),
                    "title": item.get("title", ""),
                    "source": "prism_mcp",
                })
            return docs
        except Exception as e:
            print(f"⚠️ Prism MCP 检索失败: {e}")
            return []

    async def _prism_reachable(self) -> bool:
        """轻量探测 Prism HTTP 服务是否可用（避免每次启动 MCP 子进程的开销）"""
        import os
        base_url = os.getenv("PRISM_BASE_URL", "http://127.0.0.1:5001").rstrip("/")
        try:
            import asyncio
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    base_url.split("//")[-1].split(":")[0],
                    int(base_url.rsplit(":", 1)[-1] or 5001),
                ),
                timeout=0.5,
            )
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return True
        except Exception:
            return False
    
    def _log_search_results(self, query: str, relevant_docs: List[Dict[str, Any]],
                            source: str = "unknown"):
        """记录搜索结果日志"""
        if relevant_docs:
            print(f"🔍 知识库检索结果 [{source}] (查询: '{query}'):")
            for i, doc in enumerate(relevant_docs, 1):
                score = doc.get('score', 0)
                category = doc.get('category', '未知')
                content = doc.get('content', '')[:80]
                print(f"  {i}. [相关度:{score:.3f}] [分类:{category}] {content}...")
            print(f"📊 知识库统计: 共检索到 {len(relevant_docs)} 条相关知识 (来源: {source})")
        else:
            print(f"⚠️ 知识库检索 [{source}]: 未找到与 '{query}' 相关的知识")
