"""
记忆管理 API —— 长期记忆 / 对话账本 / 注入上下文预览

核心端点 `/context-preview` 用于证明"记忆真的会进入 prompt"：
输入一个问题，直接返回当前会注入给 LLM 的完整上下文文本。
"""

import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional

router = APIRouter(prefix="/api/memory", tags=["记忆管理"])

DEFAULT_USER = "default_user"


def _svc():
    from services.memory_service import MemoryService
    return MemoryService()


def _current_session() -> str:
    try:
        import api.chat_handler as ch
        return ch.global_session_id
    except Exception:
        return "default"


class MemoryCreate(BaseModel):
    memory_type: str = "user"        # user / feedback / project / reference
    name: str
    description: str
    content: str
    importance: int = 1
    user_id: Optional[str] = None


class CompressRequest(BaseModel):
    session_id: Optional[str] = None


@router.get("/stats", summary="记忆统计")
async def get_stats() -> Dict[str, Any]:
    """账本 / 长期记忆 / 摘要 的条数与存储位置"""
    svc = _svc()
    session_id = _current_session()
    stats = {
        "session_id": session_id,
        "conversation_total": 0,
        "conversation_current_session": 0,
        "compact_summaries": 0,
        "snipped_messages": 0,
        "memory_entries": 0,
        "memory_by_type": {},
        "db_path": os.getenv("INSURMATE_DB_PATH") or os.getenv("DATABASE_URL", "sqlite:///data/insurmate.db"),
    }
    try:
        from db.base.session_manager import SessionManager
        from db.models import ConversationMessage, MemoryEntry
        sm = SessionManager()
        with sm.session_scope() as s:
            stats["conversation_total"] = s.query(ConversationMessage).count()
            stats["conversation_current_session"] = s.query(ConversationMessage).filter(
                ConversationMessage.session_id == session_id
            ).count()
            # 只统计"仍在上下文中的"摘要行（is_compacted=0）。
            # 已被后续压缩覆盖的旧摘要仍留在库里供审计，但不该算进展示口径——
            # 旧实现统计全部行，导致看板上"压缩摘要"数字只增不减（实测 64）。
            stats["compact_summaries"] = s.query(ConversationMessage).filter(
                ConversationMessage.is_compact_summary == 1,
                ConversationMessage.is_compacted == 0,
            ).count()
            stats["compact_summaries_archived"] = s.query(ConversationMessage).filter(
                ConversationMessage.is_compact_summary == 1,
                ConversationMessage.is_compacted == 1,
            ).count()
            stats["snipped_messages"] = s.query(ConversationMessage).filter(
                ConversationMessage.is_snipped == 1
            ).count()
            stats["memory_entries"] = s.query(MemoryEntry).filter(
                MemoryEntry.is_active == 1
            ).count()
            for r in s.query(MemoryEntry).filter(MemoryEntry.is_active == 1).all():
                key = r.memory_type
                stats["memory_by_type"][key] = stats["memory_by_type"].get(key, 0) + 1
        sm.close()
    except Exception as e:
        stats["error"] = str(e)
    return {"status": "success", "stats": stats}


@router.get("/entries", summary="长期记忆列表")
async def list_entries(memory_type: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    svc = _svc()
    try:
        if memory_type:
            rows = svc.memory.search_by_type(DEFAULT_USER, memory_type, limit=limit)
        else:
            rows = svc.memory.recall(DEFAULT_USER, "", limit=limit)
        return {"status": "success", "entries": rows, "count": len(rows)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/entries", summary="新增长期记忆")
async def create_entry(item: MemoryCreate) -> Dict[str, Any]:
    svc = _svc()
    try:
        row = svc.remember(
            item.user_id or DEFAULT_USER,
            item.memory_type,
            item.name,
            item.description,
            item.content,
            item.importance,
        )
        return {"status": "success", "entry": row}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/entries/{memory_id}", summary="删除长期记忆（软删除）")
async def delete_entry(memory_id: int) -> Dict[str, Any]:
    svc = _svc()
    try:
        ok = svc.memory.deactivate(memory_id)
        if not ok:
            raise HTTPException(status_code=404, detail="记忆不存在")
        return {"status": "success", "deleted": memory_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversation", summary="对话账本")
async def get_conversation(session_id: Optional[str] = None, limit: int = 100) -> Dict[str, Any]:
    svc = _svc()
    sid = session_id or _current_session()
    try:
        msgs = svc.conversation.get_messages(sid, include_compact_summary=True)
        if limit:
            msgs = msgs[-limit:]
        return {"status": "success", "session_id": sid, "messages": msgs, "count": len(msgs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/context-preview", summary="预览当前会注入 LLM 的上下文")
async def context_preview(query: str = "", session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    面试/调试利器：直接看到"记忆注入"的真实内容。

    返回三段式上下文原文（摘要 / 最近对话 / 长期记忆），
    这就是 consultation/consultation prompt 里实际拼进去的内容。
    """
    svc = _svc()
    sid = session_id or _current_session()
    try:
        ctx = svc.get_prompt_context(sid, DEFAULT_USER, query=query or "", limit=6)
        return {
            "status": "success",
            "session_id": sid,
            "query": query,
            "context": ctx,
            "has_summary": "【历史会话摘要】" in ctx,
            "has_recent": "【最近对话】" in ctx,
            "has_memory": "【用户长期记忆】" in ctx,
            "char_count": len(ctx),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/compress", summary="手动触发压缩")
async def trigger_compress(req: CompressRequest) -> Dict[str, Any]:
    svc = _svc()
    sid = req.session_id or _current_session()
    try:
        import api.chat_handler as ch
        result = await svc.maybe_compress(ch.task_agent.llm, sid, DEFAULT_USER)
        return {"status": "success", "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
