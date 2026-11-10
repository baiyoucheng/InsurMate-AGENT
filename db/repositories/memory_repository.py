"""
长期记忆 Repository（仿 Claude Code Memdir）

职责：
1. 写入/更新记忆条目（四类：user/feedback/project/reference）
2. 按 user_id + 关键词召回相关记忆（简化版，不用向量）
3. 维护 importance / access_count（热度与鲜度）
"""

import re
from typing import List, Dict, Any, Optional
from datetime import datetime

from db.base.session_manager import SessionManager
from db.models import MemoryEntry


class MemoryRepository:
    """长期记忆数据访问"""

    MEMORY_TYPES = ("user", "feedback", "project", "reference")

    def __init__(self, session_manager: Optional[SessionManager] = None):
        self.session_manager = session_manager or SessionManager()

    def upsert(self, user_id: str, memory_type: str, name: str,
               description: str, content: str,
               importance: int = 1) -> Dict[str, Any]:
        """
        写入或更新记忆（按 user_id + name 去重）。
        已存在则合并内容并提升 importance（体现"同一事实被多次确认"）。
        """
        if memory_type not in self.MEMORY_TYPES:
            memory_type = "user"

        with self.session_manager.session_scope() as session:
            existing = (
                session.query(MemoryEntry)
                .filter(
                    MemoryEntry.user_id == user_id,
                    MemoryEntry.name == name,
                    MemoryEntry.is_active == 1,
                )
                .first()
            )
            if existing:
                # 内容不同则追加（保留历史观察）
                if content and content not in (existing.content or ""):
                    existing.content = f"{existing.content}\n{content}"
                existing.description = description or existing.description
                # 重复确认只累计 evidence_count，不再自增 importance。
                # 旧实现每次 upsert 就 +1（上限 5），使 importance=5 变成"被重写几次"的产物，
                # 而不是语义重要度——这正是记忆库里出现 importance=5 预约记录的原因。
                existing.evidence_count = (existing.evidence_count or 0) + 1
                existing.updated_at = datetime.utcnow()
                session.flush()
                return self._to_dict(existing)

            entry = MemoryEntry(
                user_id=user_id,
                memory_type=memory_type,
                name=name,
                description=description,
                content=content,
                importance=importance,
                evidence_count=0,
                access_count=0,
                is_active=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            session.add(entry)
            session.flush()
            return self._to_dict(entry)

    def recall(self, user_id: str, query: str = "", limit: int = 5,
               bump: bool = False) -> List[Dict[str, Any]]:
        """
        召回相关记忆（关键词命中 + importance 排序，不做向量检索）。

        对齐 Claude Code：注入前按相关性挑少量，挑不准就不注入。

        bump=False（默认）：**不**增加 access_count。
            旧实现每次 recall 都 +1，而 extract_memories 又用 recall 去取"已有清单"，
            于是每轮提取都把几十条记忆的"召回次数"刷高（实测 140），
            这个数字完全失真。读操作不该有写副作用。
        """
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(MemoryEntry)
                .filter(MemoryEntry.user_id == user_id, MemoryEntry.is_active == 1)
                .all()
            )

            if not rows:
                return []

            keywords = self._extract_keywords(query) if query else []
            scored = []
            for row in rows:
                text = f"{row.name} {row.description} {row.content}"
                hit = sum(1 for kw in keywords if kw in text)
                # 综合分：关键词命中权重高，其次 importance。
                # 不再计入 access_count —— 那是"被读了几次"，不是"有多重要"，
                # 计入后会让越常被注入的记忆越容易被注入，形成自我强化的偏差。
                score = hit * 10 + (row.importance or 1) * 2
                if keywords and hit == 0 and (row.importance or 1) < 3:
                    continue  # 无关键词命中且不重要 → 不注入
                scored.append((score, row))

            scored.sort(key=lambda x: x[0], reverse=True)
            top = [r for _, r in scored[:limit]]

            if bump:
                for r in top:
                    r.access_count = (r.access_count or 0) + 1
                session.flush()

            return [self._to_dict(r) for r in top]

    def list_active(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        列出全部有效记忆（无副作用）。

        供 extract_memories 取"已有记忆清单"用——它只需要读，不该刷 access_count。
        """
        return self.search_by_type(user_id, None, limit=limit)

    def search_by_type(self, user_id: str, memory_type: str = None,
                       limit: int = 20, include_inactive: bool = False) -> List[Dict[str, Any]]:
        """按类型列出记忆（memory_type=None 表示全部）"""
        with self.session_manager.session_scope() as session:
            query = session.query(MemoryEntry).filter(MemoryEntry.user_id == user_id)
            if not include_inactive:
                query = query.filter(MemoryEntry.is_active == 1)
            if memory_type:
                query = query.filter(MemoryEntry.memory_type == memory_type)
            rows = (
                query.order_by(MemoryEntry.importance.desc(), MemoryEntry.updated_at.desc())
                .limit(limit)
                .all()
            )
            return [self._to_dict(r) for r in rows]

    def prune(self, user_id: str, max_entries: int = 30,
              min_importance_to_keep: int = 3) -> int:
        """
        记忆库自我整理（AutoDream-lite）：条数超限时软删除低价值条目。

        保留优先级：importance 高 → evidence_count 高 → updated_at 新。
        importance ≥ min_importance_to_keep 的一律保留（核心偏好不受条数限制）。
        """
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(MemoryEntry)
                .filter(MemoryEntry.user_id == user_id, MemoryEntry.is_active == 1)
                .all()
            )
            if len(rows) <= max_entries:
                return 0

            def keep_priority(r):
                return (
                    1 if (r.importance or 1) >= min_importance_to_keep else 0,
                    r.importance or 1,
                    r.evidence_count or 0,
                    r.updated_at or datetime.min,
                )

            ranked = sorted(rows, key=keep_priority, reverse=True)
            protected = [r for r in ranked
                         if (r.importance or 1) >= min_importance_to_keep]
            rest = [r for r in ranked if r not in protected]

            # 受保护的照留；剩余额度按排序补足
            slots = max(0, max_entries - len(protected))
            keep = set(id(r) for r in protected) | set(id(r) for r in rest[:slots])

            removed = 0
            for r in rows:
                if id(r) not in keep:
                    r.is_active = 0
                    removed += 1
            session.flush()
            return removed

    def deactivate(self, memory_id: int) -> bool:
        """软删除记忆"""
        with self.session_manager.session_scope() as session:
            row = session.query(MemoryEntry).filter(MemoryEntry.id == memory_id).first()
            if not row:
                return False
            row.is_active = 0
            return True

    @staticmethod
    def _extract_keywords(query: str) -> List[str]:
        """
        提取关键词：对中文串做 2/3/4 字滑窗切分（无需分词库），英文按 3+ 字母切。
        这样"重疾险对比"能拆出"重疾""重疾险""对比"等，提高命中率。
        """
        if not query:
            return []
        out, seen = [], set()

        def add(word: str):
            if word and word not in seen:
                seen.add(word)
                out.append(word)

        # 英文词
        for m in re.findall(r"[A-Za-z]{3,}", query):
            add(m.lower())

        # 中文滑窗（2/3/4 字）
        for m in re.findall(r"[\u4e00-\u9fa5]{2,}", query):
            for size in (4, 3, 2):
                for i in range(len(m) - size + 1):
                    add(m[i:i + size])
        return out

    @staticmethod
    def _to_dict(row: MemoryEntry) -> Dict[str, Any]:
        return {
            "id": row.id,
            "user_id": row.user_id,
            "memory_type": row.memory_type,
            "name": row.name,
            "description": row.description,
            "content": row.content,
            "importance": row.importance,
            "evidence_count": row.evidence_count,
            "access_count": row.access_count,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
