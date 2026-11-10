"""
对话账本 Repository（Transcript）

职责：
1. 追加写入每轮消息（user/assistant/tool）
2. 按 session 读取消息（用于会话恢复）
3. 统计 token 估算（用于触发压缩）
4. 写入/读取压缩摘要记录
"""

from typing import List, Dict, Any, Optional
from datetime import datetime

from db.base.session_manager import SessionManager
from db.models import ConversationMessage


class ConversationRepository:
    """对话账本数据访问"""

    def __init__(self, session_manager: Optional[SessionManager] = None):
        self.session_manager = session_manager or SessionManager()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """粗略 token 估算（中文约 1 token ≈ 1.6 字符）"""
        return max(1, int(len(text or "") / 1.6))

    def append_message(self, session_id: str, role: str, content: str,
                       user_id: str = "default_user", agent: str = None,
                       is_compact_summary: bool = False) -> int:
        """追加一条消息到账本，返回 id"""
        with self.session_manager.session_scope() as session:
            msg = ConversationMessage(
                session_id=session_id,
                user_id=user_id,
                role=role,
                content=content,
                agent=agent,
                is_compact_summary=1 if is_compact_summary else 0,
                token_estimate=self._estimate_tokens(content),
                created_at=datetime.utcnow(),
            )
            session.add(msg)
            session.flush()
            return msg.id

    def get_messages(self, session_id: str, limit: int = None,
                     include_compact_summary: bool = True,
                     only_uncompacted: bool = False) -> List[Dict[str, Any]]:
        """按时间顺序读取会话消息"""
        with self.session_manager.session_scope() as session:
            query = session.query(ConversationMessage).filter(
                ConversationMessage.session_id == session_id
            )
            if not include_compact_summary:
                query = query.filter(ConversationMessage.is_compact_summary == 0)
            if only_uncompacted:
                # 只取仍在上下文中的消息（未被任何一层压缩覆盖）
                query = query.filter(ConversationMessage.is_compacted == 0)
            query = query.order_by(ConversationMessage.id)
            if limit:
                # 取最后 limit 条（仍需按时间正序返回）
                rows = query.all()[-limit:]
            else:
                rows = query.all()
            return [self._to_dict(r) for r in rows]

    def mark_compacted(self, message_ids: List[int], level: int) -> int:
        """把一批消息标记为"已被第 level 层压缩覆盖"，返回标记条数"""
        if not message_ids:
            return 0
        with self.session_manager.session_scope() as session:
            count = (
                session.query(ConversationMessage)
                .filter(ConversationMessage.id.in_(message_ids))
                .update(
                    {ConversationMessage.is_compacted: 1,
                     ConversationMessage.compact_level: level},
                    synchronize_session=False,
                )
            )
            return count

    def get_compaction_stats(self, session_id: str) -> Dict[str, Any]:
        """各层压缩统计（供 /api/memory/stats 展示）"""
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(
                    ConversationMessage.compact_level,
                    ConversationMessage.is_compact_summary,
                    ConversationMessage.is_compacted,
                )
                .filter(ConversationMessage.session_id == session_id)
                .all()
            )
            levels = {1: 0, 2: 0, 3: 0, 4: 0}
            live_summaries = 0
            compacted = 0
            for level, is_summary, is_compacted in rows:
                if is_compacted:
                    compacted += 1
                    if level in levels:
                        levels[level] += 1
                elif is_summary:
                    live_summaries += 1
            return {
                "by_level": levels,
                "compacted_messages": compacted,
                "live_summaries": live_summaries,
                "total_messages": len(rows),
            }

    def get_total_tokens(self, session_id: str) -> int:
        """会话累计 token 估算（用于压缩阈值判断）"""
        with self.session_manager.session_scope() as session:
            rows = session.query(ConversationMessage).filter(
                ConversationMessage.session_id == session_id
            ).all()
            return sum(r.token_estimate or 0 for r in rows)

    def get_latest_compact_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """取最近一次压缩摘要"""
        with self.session_manager.session_scope() as session:
            row = (
                session.query(ConversationMessage)
                .filter(
                    ConversationMessage.session_id == session_id,
                    ConversationMessage.is_compact_summary == 1,
                )
                .order_by(ConversationMessage.id.desc())
                .first()
            )
            return self._to_dict(row) if row else None

    def delete_session(self, session_id: str) -> int:
        """删除会话账本（隐私清理）"""
        with self.session_manager.session_scope() as session:
            count = session.query(ConversationMessage).filter(
                ConversationMessage.session_id == session_id
            ).delete()
            return count

    def get_session_ids(self, user_id: str = None, limit: int = 20) -> List[str]:
        """列出会话 id（按最近活跃排序）"""
        with self.session_manager.session_scope() as session:
            query = session.query(ConversationMessage.session_id)
            if user_id:
                query = query.filter(ConversationMessage.user_id == user_id)
            rows = query.order_by(ConversationMessage.id.desc()).limit(500).all()
            seen, out = set(), []
            for (sid,) in rows:
                if sid not in seen:
                    seen.add(sid)
                    out.append(sid)
                if len(out) >= limit:
                    break
            return out

    @staticmethod
    def _to_dict(row: ConversationMessage) -> Dict[str, Any]:
        return {
            "id": row.id,
            "session_id": row.session_id,
            "user_id": row.user_id,
            "role": row.role,
            "content": row.content,
            "agent": row.agent,
            "is_compact_summary": bool(row.is_compact_summary),
            "is_snipped": bool(row.is_snipped),
            "is_compacted": bool(row.is_compacted),
            "compact_level": row.compact_level,
            "original_content": row.original_content,
            "token_estimate": row.token_estimate,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
