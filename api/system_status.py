"""
系统状态 API — 供前端展示模型配置 / 检索来源 / RAG 集成状态

返回字段：
- chat_model / chat_base_url     对话模型与端点
- embedding_model                向量模型
- retriever_source               当前检索来源（prism_mcp / local_faiss / local_keyword / none）
- prism_reachable                Prism RAG 服务是否连通（TCP 探测 + 登录）
- knowledge_count                知识库文档数
- faiss_ready                    本地向量索引是否就绪
- skill_count                    运行时 skill 数量
- memory_tables_ready            记忆表（账本/长期记忆）是否可用
"""

import os
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Dict, Any

router = APIRouter(prefix="/api/system", tags=["系统状态"])


class RagConfigUpdate(BaseModel):
    """前端可调整的检索策略（全部可选）"""
    mode: str | None = None              # normal / agent
    rewrite_query: bool | None = None
    use_raptor: bool | None = None
    use_reasoning: bool | None = None
    agentic_on_complex: bool | None = None
    kb_ids: str | None = None
    # 跨域编排（复合任务并行 fork 4 个只读子 Agent）
    composite_enabled: bool | None = None
    composite_workers: dict | None = None
    # 咨询域 有界 ReAct 工具循环（与 workflow 基线做 A/B 对比）
    consultation_react_enabled: bool | None = None


@router.get("/rag-config", summary="读取当前检索策略")
async def get_rag_config() -> Dict[str, Any]:
    """返回当前生效的 Prism 检索策略（运行时配置）"""
    from config.runtime_config import runtime_config
    return {"status": "success", "config": runtime_config.get_rag()}


@router.put("/rag-config", summary="更新检索策略（无需重启）")
async def update_rag_config(cfg: RagConfigUpdate) -> Dict[str, Any]:
    """
    更新检索策略，立即对后续咨询生效。

    - mode: normal（普通单轮 RAG）/ agent（Agentic 多轮，最多5轮，更慢更全）
    - rewrite_query: 是否先用 LLM 改写查询
    - use_raptor: 是否启用 RAPTOR 分层检索
    - use_reasoning: 是否启用深度思考（更准但明显更慢）
    - agentic_on_complex: 复杂问题是否自动切 agent 模式
    - kb_ids: 知识库 ID（逗号分隔，默认 3 = 电话中心库）
    """
    from config.runtime_config import runtime_config
    updated = runtime_config.update_rag(
        mode=cfg.mode,
        rewrite_query=cfg.rewrite_query,
        use_raptor=cfg.use_raptor,
        use_reasoning=cfg.use_reasoning,
        agentic_on_complex=cfg.agentic_on_complex,
        kb_ids=cfg.kb_ids,
        composite_enabled=cfg.composite_enabled,
        composite_workers=cfg.composite_workers,
        consultation_react_enabled=cfg.consultation_react_enabled,
    )
    return {"status": "success", "config": updated}


@router.post("/rag-config/reset", summary="恢复检索策略默认值")
async def reset_rag_config() -> Dict[str, Any]:
    """恢复为环境变量默认值"""
    from config.runtime_config import runtime_config
    return {"status": "success", "config": runtime_config.reset()}


@router.get("/status", summary="获取系统状态")
async def get_system_status() -> Dict[str, Any]:
    """返回模型配置、检索来源、RAG 集成状态等运行信息"""
    status: Dict[str, Any] = {}

    # 1) 模型配置
    status["chat_model"] = os.getenv("LLM_MODEL", "unknown")
    status["chat_base_url"] = os.getenv("LLM_BASE_URL", "")
    status["embedding_model"] = os.getenv("EMBEDDING_MODEL", "unknown")
    status["embedding_base_url"] = os.getenv("EMBEDDING_BASE_URL", "")

    # 2) 检索来源（取最近一次咨询的检索结果；无则探测默认）
    retriever_source = "none"
    prism_reachable = False
    knowledge_count = 0
    faiss_ready = False
    try:
        from agents.consultant.knowledge_retriever import KnowledgeRetriever
        retriever = KnowledgeRetriever()
        retriever_source = getattr(retriever, "last_source", "none") or "none"
        # 探测 Prism 连通性（不阻塞主流程，0.5s 超时）
        try:
            prism_reachable = await retriever._prism_reachable()
        except Exception:
            prism_reachable = False
    except Exception:
        pass

    try:
        from services.knowledge_service import KnowledgeService
        svc = KnowledgeService()
        knowledge_count = svc.get_documents_count() or 0
        faiss_ready = bool(getattr(svc, "index", None))
    except Exception:
        pass

    status["retriever_source"] = retriever_source
    status["prism_reachable"] = prism_reachable
    status["knowledge_count"] = knowledge_count
    status["faiss_ready"] = faiss_ready

    # RAG 主库（Prism 电话中心知识库）与降级库区分
    from config.runtime_config import runtime_config
    _rag = runtime_config.get_rag()
    status["rag_kb_name"] = "电话中心知识库" if str(_rag.get("kb_ids", "3")).strip() == "3" else "指定知识库"
    status["rag_default_ids"] = _rag.get("kb_ids", "3")
    status["rag_mode"] = _rag.get("mode", "normal")
    status["rag_config"] = _rag
    status["fallback_kb_count"] = knowledge_count

    # 3) skill 数量
    try:
        from agents.skill_manager import SkillManager
        status["skill_count"] = len(SkillManager().list_skills())
    except Exception:
        status["skill_count"] = 0

    # 4) 记忆表就绪
    try:
        from db.base.session_manager import SessionManager
        from db.models import ConversationMessage, MemoryEntry
        sm = SessionManager()
        status["memory_tables_ready"] = True
        sm.close()
    except Exception:
        status["memory_tables_ready"] = False

    return status
