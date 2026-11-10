"""
记忆服务 —— 统一封装「账本 + 长期记忆 + 四层压缩」

设计参考 Claude Code（refenrence/记忆.md 8.3.4）：
- 账本（Transcript）：完整会话流水，落 SQLite，用于恢复/回放/审计
- 长期记忆（Memdir）：四类持久事实（user/feedback/project/reference）
- 压缩：四级渐进，成本与上下文压力递增
    L1 Snip          无 LLM，同步       ── 清超长消息 + 旧摘要（原文搬 original_content）
    L2 MicroCompact  无 LLM，同步       ── 时间驱动的低价值清理
    L3 Collapse      小模型，异步准备 + 同步应用 ── 局部片段折叠
    L4 AutoCompact   LLM，同步阻塞      ── 9 段式摘要兜底 + 熔断

**每一层都必须让有效 token 下降**，否则不算压缩成功。
旧实现只追加摘要、从不标记原文，`_effective_tokens` 一点没降，
于是每轮都超阈值、每轮都调 LLM 重压一次（用户看到"每轮都在压缩"的根因）。

关键原则（笔记强调）：异步准备、同步应用；压缩过程本身是同步阻塞的。
"""

import os
import asyncio
from typing import List, Dict, Any, Optional

from db.repositories.conversation_repository import ConversationRepository
from db.repositories.memory_repository import MemoryRepository

# 压缩阈值（token 估算）
SNIP_TOKEN_THRESHOLD = int(os.getenv("MEMORY_SNIP_THRESHOLD", "3000"))
AUTOCOMPACT_TOKEN_THRESHOLD = int(os.getenv("MEMORY_COMPACT_THRESHOLD", "6000"))
# L3 Collapse 在 AutoCompact 之前启动（对应 CC 的 ~90% vs ~93% 水位）
COLLAPSE_TOKEN_THRESHOLD = int(
    os.getenv("MEMORY_COLLAPSE_THRESHOLD", str(int(AUTOCOMPACT_TOKEN_THRESHOLD * 0.6)))
)
RECENT_KEEP_MESSAGES = int(os.getenv("MEMORY_RECENT_KEEP", "4"))
# Snip 只清理超过该字符数的超长消息，普通对话不受影响
SNIP_LONG_MESSAGE_CHARS = int(os.getenv("MEMORY_SNIP_LONG_CHARS", "800"))
# MicroCompact：距最后一条消息超过该分钟数，判定"缓存已冷"，做更激进清理
MICRO_COMPACT_IDLE_MIN = int(os.getenv("MEMORY_MICRO_IDLE_MIN", "30"))
# AutoCompact 连续失败多少次触发熔断（CC 是 3 次）
COMPACT_FAILURE_CIRCUIT = int(os.getenv("MEMORY_COMPACT_CIRCUIT", "3"))

SNIP_PLACEHOLDER = "[old tool result content cleared]"


class MemoryService:
    """记忆服务：账本读写、记忆提取/召回、两级压缩"""

    def __init__(self, conversation_repo: Optional[ConversationRepository] = None,
                 memory_repo: Optional[MemoryRepository] = None):
        self.conversation = conversation_repo or ConversationRepository()
        self.memory = memory_repo or MemoryRepository()
        # 压缩状态（进程级）
        self._pending_collapse: Optional[Dict[str, Any]] = None   # L3 异步准备好的折叠
        self._collapse_task = None                                 # L3 后台任务句柄
        self._last_compacted_max_id = 0                            # L4 水位：避免无新消息重压
        self._compact_failures = 0                                 # L4 连续失败计数
        self._compact_disabled = False                             # L4 熔断开关

    # ===================== 账本：写入 =====================

    def record_turn(self, session_id: str, user_input: str,
                    assistant_reply: str, agent: str = None,
                    user_id: str = "default_user") -> None:
        """记录一轮完整对话到账本"""
        try:
            if user_input:
                self.conversation.append_message(
                    session_id, "user", user_input, user_id=user_id
                )
            if assistant_reply:
                self.conversation.append_message(
                    session_id, "assistant", assistant_reply,
                    user_id=user_id, agent=agent
                )
        except Exception as e:
            print(f"⚠️ 账本写入失败: {e}")

    def get_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """读取会话历史（用于恢复上下文）"""
        try:
            return self.conversation.get_messages(session_id, limit=limit)
        except Exception as e:
            print(f"⚠️ 账本读取失败: {e}")
            return []

    # ===================== 长期记忆 =====================

    def remember(self, user_id: str, memory_type: str, name: str,
                 description: str, content: str, importance: int = 1) -> Optional[Dict[str, Any]]:
        """写入一条长期记忆"""
        try:
            return self.memory.upsert(user_id, memory_type, name, description,
                                      content, importance)
        except Exception as e:
            print(f"⚠️ 记忆写入失败: {e}")
            return None

    def recall_for_prompt(self, user_id: str, query: str, limit: int = 5) -> str:
        """
        召回记忆并格式化为可注入 prompt 的文本片段。
        没有相关记忆时返回空串（不污染 prompt）。
        """
        try:
            entries = self.memory.recall(user_id, query, limit=limit)
        except Exception as e:
            print(f"⚠️ 记忆召回失败: {e}")
            return ""
        if not entries:
            return ""
        lines = ["\n\n## 关于该用户的长期记忆（供参考，不要直接复述）"]
        for e in entries:
            lines.append(f"- [{e['memory_type']}] {e['description']}：{e['content'][:200]}")
        return "\n".join(lines)

    async def extract_memories(self, llm, user_input: str, assistant_reply: str,
                               user_id: str = "default_user") -> List[Dict[str, Any]]:
        """
        从一轮对话中提取值得长期保存的记忆（仿 Claude Code extractMemories）。

        只提取"无法从代码/事实推导"的高价值信息：
        用户画像、明确偏好/反馈、进行中的事项、外部指针。
        """
        # 取已有记忆清单，让 LLM 复用同一 name（避免"同一事实存成多条"）
        # 用 list_active（无副作用），不能用 recall —— recall 在旧实现里会刷 access_count，
        # 导致每轮提取都把所有记忆的"召回次数"+1，数据完全失真。
        existing_hint = ""
        try:
            rows = self.memory.list_active(user_id, limit=30)
            if rows:
                existing_hint = "\n【已有记忆（若与下列某条表达同一事实，请复用其 name，不要新建）】\n" + chr(10).join(
                    "- " + r["name"] + "：" + r["description"] for r in rows[:20]
                ) + "\n"
        except Exception:
            pass

        prompt = (
            "你是记忆提取助手。判断下面这轮对话是否包含值得长期记住的信息。\n"
            "只提取以下四类，没有就输出 NONE：\n"
            "1. user：用户的身份/偏好/风险承受能力等画像\n"
            "2. feedback：用户明确表达的偏好或纠正（如'我不想要分红型'）\n"
            "3. project：用户正在进行的事项/决策（如'客户在对比两份重疾险'）\n"
            "4. reference：外部指针（保单号、客户经理、案例编号）\n\n"
            "【最重要的排除规则】只存「无法从系统状态推导」的事实，以下一律不记录：\n"
            "- 不要记录机器人自己说过的话（如\"机器人推荐了孙丽、张伟\"）——那是系统输出，不是用户事实\n"
            "- 不要记录已经落库的预约/排班/订单（时间、顾问、项目）——查数据库即可得到\n"
            "- 不要记录知识库里能查到的公司信息、条款、热线电话\n"
            "- 不要记录本次对话的临时槽位（时间/时长/方式）\n"
            "判断标准：这条信息明天打开新会话还用得上吗？只用一次的就不要存。\n\n"
            "【重要】同一事实只能有一条记忆。若与已有记忆表达同一件事，必须复用其 name。\n"
            "name 命名规则：用稳定、通用的 kebab-case（如 advisor-preference / insurance-goal），\n"
            "不要每次换同义词（advisor-zhang-wei 与 insurance-advisor-zhang-wei 属同一件事）。\n"
            "importance 取值 1-5：1=一般偏好 2=明确偏好 3=长期约束 4=硬性约束 5=身份级画像。\n"
            "默认给 1，只有用户明确表达\"只考虑/不考虑/必须/接受不了\"时才给 3 以上。\n"
            f"{existing_hint}\n"
            "输出格式（每行一条，最多 3 条）：\n"
            "类型|kebab-case名称|一句话描述|完整内容|importance\n\n"
            f"用户：{user_input}\n机器人：{assistant_reply}\n\n"
            "如果无有价值信息，只输出 NONE。"
        )
        try:
            resp = await llm.ainvoke([{"role": "user", "content": prompt}])
            text = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            if not text or text.upper().startswith("NONE"):
                return []

            saved = []
            for line in text.splitlines():
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 4:
                    continue
                mtype, name, desc, content = parts[0], parts[1], parts[2], parts[3]
                if mtype not in ("user", "feedback", "project", "reference"):
                    continue
                # importance 由 LLM 按语义给出；缺省为 1（不再靠重写次数累加）
                importance = 1
                if len(parts) >= 5:
                    try:
                        importance = max(1, min(5, int(parts[4])))
                    except (ValueError, TypeError):
                        importance = 1
                entry = self.remember(user_id, mtype, name, desc, content,
                                      importance=importance)
                if entry:
                    saved.append(entry)
            return saved
        except Exception as e:
            print(f"⚠️ 记忆提取失败: {e}")
            return []

    # ===================== 记忆整理（AutoDream-lite）=====================

    def prune_memories(self, user_id: str = "default_user",
                       max_entries: int = 30) -> int:
        """
        整理记忆库：条数超限时淘汰低价值条目。

        对应 Claude Code 的 AutoDream（合并/去重/精简），这里先做最小可用版：
        保留 importance 高 → evidence_count 高 → 更新近的，核心偏好不受条数限制。
        """
        try:
            removed = self.memory.prune(user_id, max_entries=max_entries)
            if removed:
                print(f"🧹 记忆整理：淘汰 {removed} 条低价值记忆（上限 {max_entries}）")
            return removed
        except Exception as e:
            print(f"⚠️ 记忆整理失败: {e}")
            return 0

    # ===================== 四层压缩 =====================

    async def maybe_compress(self, llm, session_id: str, user_id: str = "default_user",
                             task_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        按需依次执行四层压缩（由弱到强，逐层检查）。

        返回各层是否触发 + 摘要 + token 变化，供 UI 展示"压缩后下降多少"。

        每一层都必须实际降低 `_effective_tokens`。旧实现只追加摘要不标记原文，
        导致 token 量恒不下降 → 每轮都超阈值 → 每轮都重压（用户看到的压缩风暴）。
        """
        result = {
            "snip": False, "micro": False, "collapse": False, "autocompact": False,
            "summary": "", "before_tokens": 0, "after_tokens": 0,
            "drop_pct": 0.0, "rebalance": "",
        }
        if self._compact_disabled:
            return result

        try:
            result["before_tokens"] = self._effective_tokens(session_id)

            # 先落地上一轮异步准备好的折叠结果（"异步准备、同步应用"）
            if self._apply_pending_collapse(session_id):
                result["collapse"] = True

            # 摘要行收敛：任何时刻只保留最新 1 条存活摘要，其余标记为已覆盖。
            # 旧实现只追加、从不收敛，同一会话能堆到 64 条（实测 6-7 条残留）。
            self._dedupe_summaries(session_id)

            # L1 Snip：无 LLM，清超长消息 + 旧摘要
            result["snip"] = self._snip_old_messages(session_id)

            # L2 MicroCompact：时间驱动的低价值清理
            result["micro"] = self._micro_compact(session_id)

            effective = self._effective_tokens(session_id)

            # L3 Collapse：到水位就启动一次后台折叠准备（本轮不等待）
            if effective >= COLLAPSE_TOKEN_THRESHOLD and not self._pending_collapse:
                self._start_collapse_prepare(llm, session_id)

            # L4 AutoCompact：兜底
            if effective >= AUTOCOMPACT_TOKEN_THRESHOLD:
                summary = await self._auto_compact(llm, session_id, user_id)
                if summary:
                    result["autocompact"] = True
                    result["summary"] = summary

            # 重平衡：CC 压缩后重读最近文件；本项目等价物是"当前任务状态"。
            # 只要本轮发生了任何一层压缩，就把活跃工作集重新注入，
            # 否则压缩会把正在办的预约槽位从上下文里抹掉。
            compressed = (result["autocompact"] or result["collapse"]
                          or result["micro"])
            if compressed and task_state:
                result["rebalance"] = self._format_task_state(task_state)

            result["after_tokens"] = self._effective_tokens(session_id)
            before = result["before_tokens"] or 1
            drop = result["before_tokens"] - result["after_tokens"]
            result["drop_pct"] = round(max(0.0, drop) / before * 100, 1)
            return result
        except Exception as e:
            print(f"⚠️ 压缩失败: {e}")
            return result

    def _dedupe_summaries(self, session_id: str) -> int:
        """
        摘要行收敛：只保留最新 1 条存活摘要，其余标记为已被压缩覆盖。

        这是"摘要行数恒定"的保证。旧实现每次压缩都 append 一条新摘要，
        旧摘要既不删也不标记，于是同一会话能累积几十条（实测 64 条），
        看板上"压缩摘要"数字越滚越大，而真正被注入的只有最新那条。
        """
        try:
            rows = self.conversation.get_messages(
                session_id, include_compact_summary=True, only_uncompacted=True
            )
            summaries = [m for m in rows if m.get("is_compact_summary")]
            if len(summaries) <= 1:
                return 0
            stale = [m["id"] for m in summaries[:-1]]
            marked = self.conversation.mark_compacted(stale, level=4)
            if marked:
                print(f"🧹 摘要收敛：折叠 {marked} 条旧摘要，只保留最新 1 条")
            return marked
        except Exception as e:
            print(f"⚠️ 摘要收敛失败: {e}")
            return 0

    def _effective_tokens(self, session_id: str) -> int:
        """
        仍在上下文中的 token 总量。

        注意：只统计 `is_compacted=0` 的消息。旧实现统计"非占位符"的全部消息，
        而那些消息在被摘要覆盖后依然留在库里、依然被计入，所以压缩后总量恒定不变。
        """
        try:
            msgs = self.conversation.get_messages(
                session_id, include_compact_summary=False, only_uncompacted=True
            )
            return sum(
                (m.get("token_estimate") or 0)
                for m in msgs
                if m.get("content") != SNIP_PLACEHOLDER
            )
        except Exception:
            return 0

    # ---------- L1：Snip ----------

    def _snip_old_messages(self, session_id: str) -> bool:
        """
        第一级：把最早的长消息内容替换为占位标记（保留消息结构，原文搬 original_content）。

        CC 的 Snip 清的是 tool_result；本项目没有 tool_result，
        等价物是"超长 assistant 消息 + 历史摘要行 + 低信息量思考块"。
        """
        try:
            # 注意：include_compact_summary=True 才能看到摘要行，但摘要行**不参与**清理，
            # 否则刚生成的摘要会被下一轮 Snip 掉（实测导致"压缩后上下文里没有摘要"）。
            messages = self.conversation.get_messages(
                session_id, include_compact_summary=True, only_uncompacted=True
            )
            candidates = (messages[:-RECENT_KEEP_MESSAGES]
                          if len(messages) > RECENT_KEEP_MESSAGES else [])
            snipped = 0
            for m in candidates:
                content = m.get("content") or ""
                if m.get("content") == SNIP_PLACEHOLDER:
                    continue
                if m.get("is_compact_summary"):
                    continue  # 摘要行是压缩产物，禁止再被清理
                # 超长消息
                if len(content) > SNIP_LONG_MESSAGE_CHARS:
                    self._replace_content(m["id"], SNIP_PLACEHOLDER)
                    snipped += 1
                    continue
                # 纯思考块/检索来源提示（对后续推理无价值）
                if content.lstrip().startswith("[THOUGHT]") and len(content) < 120:
                    self._replace_content(m["id"], SNIP_PLACEHOLDER)
                    snipped += 1
            if snipped:
                print(f"✂️ [L1 Snip] 清理 {snipped} 条低价值消息")
            return snipped > 0
        except Exception as e:
            print(f"⚠️ Snip 失败: {e}")
            return False

    def _replace_content(self, message_id: int, new_content: str) -> None:
        """
        替换指定消息内容（Snip 用）。

        关键：把原文搬进 original_content 再替换，保证可恢复
        （旧实现直接覆盖，16 条历史被永久摧毁）。
        """
        from db.models import ConversationMessage
        with self.conversation.session_manager.session_scope() as session:
            row = session.query(ConversationMessage).filter(
                ConversationMessage.id == message_id
            ).first()
            if row:
                if not row.original_content:
                    row.original_content = row.content
                row.content = new_content
                row.is_snipped = 1
                row.token_estimate = max(1, int(len(new_content) / 1.6))

    # ---------- L2：MicroCompact ----------

    def _micro_compact(self, session_id: str) -> bool:
        """
        第二级：时间驱动的激进清理。

        CC 这层的动机是 Anthropic 侧 prompt cache 过期后"反正要全量重写"；
        本项目走 DeepSeek，缓存语义不同，故诚实降级为"闲置超过 N 分钟就清理旧摘要与思考块"，
        不宣称带来缓存收益。
        """
        try:
            messages = self.conversation.get_messages(
                session_id, include_compact_summary=True, only_uncompacted=True
            )
            if not messages:
                return False
            last = messages[-1].get("created_at")
            if not last:
                return False
            from datetime import datetime, timedelta
            try:
                last_dt = datetime.fromisoformat(last)
            except ValueError:
                return False
            if datetime.utcnow() - last_dt < timedelta(minutes=MICRO_COMPACT_IDLE_MIN):
                return False

            # 闲置够久：清掉旧的压缩摘要行与纯思考块，只保留最近 N 条
            candidates = (messages[:-RECENT_KEEP_MESSAGES]
                          if len(messages) > RECENT_KEEP_MESSAGES else [])
            removed = 0
            to_compact = []
            for m in candidates:
                content = m.get("content") or ""
                if m.get("is_compact_summary") or content.lstrip().startswith("[THOUGHT]"):
                    to_compact.append(m["id"])
            removed = self.conversation.mark_compacted(to_compact, level=2)
            if removed:
                print(f"🧊 [L2 MicroCompact] 闲置 {MICRO_COMPACT_IDLE_MIN}min，清理 {removed} 条低价值内容")
            return removed > 0
        except Exception as e:
            print(f"⚠️ MicroCompact 失败: {e}")
            return False

    # ---------- L3：Collapse ----------

    def _start_collapse_prepare(self, llm, session_id: str) -> None:
        """异步准备局部摘要（本轮不等待）。"""
        try:
            messages = self.conversation.get_messages(
                session_id, include_compact_summary=False, only_uncompacted=True
            )
            if len(messages) <= RECENT_KEEP_MESSAGES * 2:
                return
            span = messages[: len(messages) - RECENT_KEEP_MESSAGES]
            span_ids = [m["id"] for m in span]
            text = "\n".join(
                f"[{m['role']}] {(m.get('content') or '')[:200]}" for m in span
            )
            self._pending_collapse = {"ids": span_ids, "text": text,
                                      "session_id": session_id}
            if llm is None:
                return
            self._collapse_task = asyncio.create_task(
                self._prepare_collapse_summary(llm, session_id, text)
            )
        except Exception as e:
            print(f"⚠️ Collapse 准备失败: {e}")

    async def _prepare_collapse_summary(self, llm, session_id: str, text: str) -> None:
        """后台生成局部摘要，结果暂存在 _collapsed_summary，等下轮同步应用。"""
        try:
            prompt = (
                "请把下面这段较早的对话压缩成一段要点摘要（不超过 200 字），"
                "保留：用户在办什么事、已经确认的信息、未解决的问题。\n"
                "不要输出寒暄和过程性描述。\n\n"
                f"对话片段：\n{text}"
            )
            resp = await llm.ainvoke([{"role": "user", "content": prompt}])
            summary = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            if summary and self._pending_collapse:
                self._pending_collapse["summary"] = summary
        except Exception as e:
            print(f"⚠️ Collapse 摘要准备失败: {e}")

    def _apply_pending_collapse(self, session_id: str) -> bool:
        """同步应用已准备好的折叠（异步准备、同步应用）。"""
        pending = self._pending_collapse
        if not pending or pending.get("session_id") != session_id:
            return False
        summary = pending.get("summary")
        if not summary:
            return False
        try:
            ids = pending.get("ids") or []
            marked = self.conversation.mark_compacted(ids, level=3)
            if marked:
                self.conversation.append_message(
                    session_id, "assistant", f"[历史片段摘要] {summary}",
                    agent="memory-compactor", is_compact_summary=True,
                )
            self._pending_collapse = None
            print(f"🧩 [L3 Collapse] 折叠 {marked} 条为 {len(summary)} 字摘要")
            return marked > 0
        except Exception as e:
            print(f"⚠️ Collapse 应用失败: {e}")
            self._pending_collapse = None
            return False

    # ---------- L4：AutoCompact ----------

    async def _auto_compact(self, llm, session_id: str, user_id: str) -> str:
        """
        第四级：LLM 结构化摘要兜底（同步阻塞），两段式 + 熔断。

        子策略 i（轻量，零 LLM）：已有折叠摘要 → 直接复用，只保留最近原文
        子策略 ii（重量）：LLM 生成 9 段摘要，**输入包含此前所有摘要**（递归压缩），
                          成功后把旧摘要与被覆盖消息一并标记，摘要行数不再累积
        """
        if self._compact_disabled:
            return ""
        try:
            messages = self.conversation.get_messages(
                session_id, include_compact_summary=False, only_uncompacted=True
            )
            if len(messages) <= RECENT_KEEP_MESSAGES:
                return ""

            old = messages[:-RECENT_KEEP_MESSAGES]
            old_ids = [m["id"] for m in old]

            # 水位：没有新消息就不重压
            max_id = max(old_ids) if old_ids else 0
            if max_id and max_id <= self._last_compacted_max_id:
                return ""

            # 子策略 i：复用折叠摘要，不调 LLM
            existing = self.conversation.get_latest_compact_summary(session_id)
            if existing and existing.get("content"):
                marked = self.conversation.mark_compacted(old_ids, level=4)
                self._last_compacted_max_id = max_id
                self._compact_failures = 0
                print(f"🗜️ [L4 AutoCompact/轻量] 复用折叠摘要，覆盖 {marked} 条历史")
                return existing["content"]

            # 子策略 ii：LLM 9 段摘要（含此前摘要，递归压缩）
            prior = (existing or {}).get("content") or ""
            old_text = "\n".join(
                f"[{m['role']}] {(m.get('content') or '')[:300]}" for m in old
            )
            prompt = (
                "请把下面的对话历史压缩成结构化摘要，必须包含 9 个部分：\n"
                "1. 核心请求 2. 关键概念 3. 涉及顾问/产品 4. 错误与纠正 "
                "5. 问题解决过程 6. 用户消息要点 7. 待办事项 8. 当前状态 9. 下一步\n\n"
                + (f"【此前的摘要（需要合并进来，不要丢弃）】\n{prior}\n\n" if prior else "")
                + f"对话历史：\n{old_text}\n\n"
                "只输出摘要正文，不超过 600 字。"
            )
            resp = await llm.ainvoke([{"role": "user", "content": prompt}])
            summary = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            if not summary:
                raise ValueError("摘要为空")

            # 写入新摘要前，先把旧摘要也标记掉 → 摘要行数恒定（旧实现无限累积到 64 条）
            # 注意：old 只含普通消息，旧摘要行不在其中，必须单独标记，
            # 否则每条新摘要都叠加成"live summary"，越压越多。
            if existing and existing.get("id"):
                self.conversation.mark_compacted([existing["id"]], level=4)
            marked = self.conversation.mark_compacted(old_ids, level=4)
            # 兜底：把该会话其余仍存活的摘要行也一并覆盖（历史上可能残留多条）
            try:
                stale = [
                    m["id"] for m in self.conversation.get_messages(
                        session_id, include_compact_summary=True, only_uncompacted=True
                    )
                    if m.get("is_compact_summary")
                ]
                if stale:
                    self.conversation.mark_compacted(stale, level=4)
            except Exception:
                pass
            self.conversation.append_message(
                session_id, "assistant", summary,
                user_id=user_id, agent="memory-compactor", is_compact_summary=True,
            )
            self._last_compacted_max_id = max_id
            self._compact_failures = 0
            print(f"🗜️ [L4 AutoCompact] 生成 {len(summary)} 字摘要（覆盖 {marked} 条历史，含旧摘要）")
            return summary
        except Exception as e:
            self._compact_failures += 1
            # 失败也推进水位：同一个坏节点不重复烧 API（CC 的熔断语义），
            # 但计数器保留，连续 3 次就整体停用
            try:
                self._last_compacted_max_id = max(self._last_compacted_max_id, 0)
            except Exception:
                pass
            print(f"⚠️ AutoCompact 失败({self._compact_failures}/{COMPACT_FAILURE_CIRCUIT}): {e}")
            if self._compact_failures >= COMPACT_FAILURE_CIRCUIT:
                self._compact_disabled = True
                print(f"🔌 AutoCompact 连续失败 {COMPACT_FAILURE_CIRCUIT} 次，已熔断（不再尝试，避免反复烧 API）")
            return ""

    @staticmethod
    def _format_task_state(task_state: Dict[str, Any]) -> str:
        """
        压缩后的"重平衡"：CC 会重读最近 5 个操作过的文件；
        本项目没有文件，等价物是"当前正在办的预约槽位"，注入后不会因压缩丢失进度。
        """
        labels = (("start_time", "时间"), ("duration", "时长"),
                  ("gender", "方式"), ("project", "项目"),
                  ("technician_name", "顾问"))
        parts = [f"{label}：{task_state[key]}" for key, label in labels
                 if task_state.get(key) and task_state.get(key) != "未知"]
        return "【当前任务状态】" + "｜".join(parts) if parts else ""

    def build_context(self, session_id: str, user_id: str = "default_user",
                      query: str = "", limit: int = 10) -> str:
        """
        组装对话上下文：最近摘要 + 最近原文 + 相关长期记忆。
        这是"压缩后如何恢复上下文"的落地实现。
        """
        parts = []

        # 1) 最近压缩摘要
        try:
            summary = self.conversation.get_latest_compact_summary(session_id)
            if summary:
                parts.append(f"【历史会话摘要】\n{summary['content']}")
        except Exception:
            pass

        # 2) 最近原文
        try:
            recent = self.conversation.get_messages(
                session_id, limit=limit, include_compact_summary=False
            )
            if recent:
                lines = ["【最近对话】"]
                for m in recent:
                    if m["content"] == SNIP_PLACEHOLDER:
                        continue
                    lines.append(f"[{m['role']}] {m['content'][:300]}")
                if len(lines) > 1:
                    parts.append("\n".join(lines))
        except Exception:
            pass

        # 3) 相关长期记忆
        mem = self.recall_for_prompt(user_id, query, limit=5)
        if mem:
            parts.append(mem)

        return "\n\n".join(parts)

    # ===================== 上下文注入（新增，核心）=====================

    def get_prompt_context(self, session_id: str, user_id: str = "default_user",
                           query: str = "", limit: int = 6,
                           roles: Optional[tuple] = None) -> str:
        """
        构造注入 prompt 的三段式上下文（修复"账本/记忆从不进 prompt"）。

        【历史会话摘要】最近一次 AutoCompact 摘要（若有）
        【最近对话】账本最近 N 轮原文（跳过已 Snip 的占位消息与摘要记录）
        【用户长期记忆】相关记忆 top5

        roles: 只保留这些角色的消息。默认 None 表示全部。
            槽位抽取场景请传 ("user",) —— 解析器只需要知道"用户说过什么"。
            把机器人自己的发言喂给它会造成自我强化：
            一旦机器人说过"和预约信息无关"，下一轮解析器就会照着判无关，
            于是形成 归类→预约→归类 的死循环（真实故障）。
        """
        NL = chr(10)
        parts = []

        # 1) 历史会话摘要
        try:
            summary = self.conversation.get_latest_compact_summary(session_id)
            if summary and summary.get("content"):
                parts.append("【历史会话摘要】" + NL + summary["content"])
        except Exception:
            pass

        # 2) 最近对话（跳过占位与摘要记录）
        try:
            recent = self.conversation.get_messages(
                session_id, limit=limit, include_compact_summary=False
            )
            lines = []
            for m in recent or []:
                content = m.get("content") or ""
                if not content or content == SNIP_PLACEHOLDER:
                    continue
                if m.get("is_snipped"):
                    continue
                if roles is not None and m.get("role") not in roles:
                    continue
                lines.append("[" + m["role"] + "] " + content[:300])
            if lines:
                parts.append("【最近对话】" + NL + NL.join(lines))
        except Exception:
            pass

        # 3) 长期记忆（按相关性召回；读操作不刷 access_count）
        try:
            mem = self.memory.recall(user_id, query or "", limit=5)
            if mem:
                mem_lines = [
                    "- [" + m["memory_type"] + "] " + m["description"] + "：" + (m["content"] or "")[:150]
                    for m in mem
                ]
                parts.append("【用户长期记忆】" + NL + NL.join(mem_lines))
        except Exception:
            pass

        return (NL + NL).join(parts)
