"""
咨询流程处理器

负责协调整个咨询流程

设计要点（面试可讲）：
1. Skill 机制：命中业务 skill 时把 skill 指引注入 prompt（渐进式披露）
2. 记忆注入：每次咨询把「会话摘要 + 最近对话 + 长期记忆」注入 prompt（修复多轮失忆）
3. 跨域编排不在此处：由主调度器的 CompositeOrchestrator 处理（咨询负责单域知识问答）
"""

from typing import AsyncGenerator, Dict, Any
from .knowledge_retriever import KnowledgeRetriever
from .consultation_classifier import ConsultationClassifier
from .response_generator import ResponseGenerator


class ConsultationProcessor:
    """咨询流程处理器"""
    
    def __init__(self, knowledge_retriever: KnowledgeRetriever, 
                 consultation_classifier: ConsultationClassifier,
                 response_generator: ResponseGenerator,
                 llm=None, skill_manager=None, memory_service=None,
                 react_tools=None, react_max_steps=None):
        self.knowledge_retriever = knowledge_retriever
        self.consultation_classifier = consultation_classifier
        self.response_generator = response_generator
        self.llm = llm
        self._skill_manager = skill_manager
        self._memory_service = memory_service
        # 有界 ReAct（开关见 runtime_config.consultation_react_enabled）；测试可注入假工具
        self._react_tools = react_tools
        self._react_max_steps = react_max_steps

    @staticmethod
    def _react_enabled() -> bool:
        """咨询域有界 ReAct 开关（默认开；关闭时行为与基线完全一致）"""
        try:
            from config.runtime_config import runtime_config
            return runtime_config.is_consultation_react_enabled()
        except Exception:
            return False
    
    @property
    def skill_manager(self):
        """懒加载 skill 管理器"""
        if self._skill_manager is None:
            from agents.skill_manager import SkillManager
            self._skill_manager = SkillManager()
        return self._skill_manager

    @property
    def memory_service(self):
        """懒加载记忆服务"""
        if self._memory_service is None:
            from services.memory_service import MemoryService
            self._memory_service = MemoryService()
        return self._memory_service

    def _memory_context(self, user_input: str, session_id: str) -> str:
        """构造可注入 prompt 的记忆上下文（失败不影响主流程）"""
        try:
            return self.memory_service.get_prompt_context(
                session_id, "default_user", query=user_input
            )
        except Exception as e:
            print(f"⚠️ 记忆上下文构造失败: {e}")
            return ""
    
    async def process_consultation(self, user_input: str, session_id: str = "default") -> str:
        """处理标准咨询（非流式）"""
        knowledge_docs = await self._retrieve(user_input)
        response = await self.response_generator.generate_response(
            user_input, knowledge_docs,
            skill_fragment=self._skill_fragment(user_input),
            memory_context=self._memory_context(user_input, session_id),
        )
        return response
    
    async def process_consultation_stream(self, user_input: str, session_id: str) -> AsyncGenerator[str, None]:
        """处理流式咨询：开关关闭走基线 workflow，开启走有界 ReAct 工具循环"""
        try:
            if self._react_enabled() and self.llm is not None:
                async for token in self._process_react_stream(user_input, session_id):
                    yield token
            else:
                async for token in self._process_baseline_stream(user_input, session_id):
                    yield token
        except Exception as e:
            yield f"[REPLY][咨询机器人]抱歉，处理您的问题时出现了错误：{str(e)}"

    async def _process_baseline_stream(self, user_input: str, session_id: str) -> AsyncGenerator[str, None]:
        """基线 workflow：一次性检索（顾问资料 + 知识库）→ 生成回答"""
        # 1. 检索知识
        knowledge_docs = await self._retrieve(user_input)

        # 1.5 透出检索来源（前端渲染为淡色思考块）
        source_note = self._source_note(knowledge_docs)
        if source_note:
            yield source_note

        # 2. 生成响应（注入 skill 指引 + 记忆上下文）
        async for token in self.response_generator.generate_response_stream(
            user_input, knowledge_docs,
            skill_fragment=self._skill_fragment(user_input),
            memory_context=self._memory_context(user_input, session_id),
        ):
            yield token

        # 3. 记录用户行为
        await self._record_consultation_behavior(user_input, knowledge_docs, session_id)

    async def _process_react_stream(self, user_input: str, session_id: str) -> AsyncGenerator[str, None]:
        """
        有界 ReAct 工具循环（只读取证）：
        规划器用原生 function calling 选工具 → ToolMessage 回灌 → 循环 ≤ max_steps；
        证据交回现有 ResponseGenerator（prompt/skill/记忆格式与基线一致，保证可比）。
        """
        from .consultation_react import ConsultationReAct

        memory_context = self._memory_context(user_input, session_id)
        react = ConsultationReAct(
            llm=self.llm,
            knowledge_retriever=self.knowledge_retriever,
            tools=self._react_tools,
            max_steps=self._react_max_steps,
        )
        async for token in react.plan_stream(user_input, memory_context=memory_context):
            yield token

        plan = react.last_plan or {}
        docs = list(plan.get("docs") or [])
        called_tools = plan.get("called_tools") or []
        used_knowledge_retrieval = False

        if plan.get("failed") or not docs:
            # 规划失败或没有任何工具证据 → 回退基线检索（保证不比基线差）
            docs = await self._retrieve(user_input)
            used_knowledge_retrieval = True
        else:
            # 合并廉价的本地顾问资料兜底（technicians 表，零外部成本）
            advisor_doc = self._advisor_fact_doc(user_input)
            if advisor_doc:
                existing = {(d.get("content") or "") for d in docs}
                if advisor_doc.get("content") not in existing:
                    docs.append(advisor_doc)

        if "knowledge_search" in called_tools:
            used_knowledge_retrieval = True
        if used_knowledge_retrieval:
            source_note = self._source_note(docs)
            if source_note:
                yield source_note

        async for token in self.response_generator.generate_response_stream(
            user_input, docs,
            skill_fragment=self._skill_fragment(user_input),
            memory_context=memory_context,
        ):
            yield token

        await self._record_consultation_behavior(user_input, docs, session_id)
    
    # ---------------- 检索来源透出 ----------------
    
    def _source_note(self, knowledge_docs: list) -> str:
        """生成检索来源提示（[THOUGHT] 标签，前端渲染为淡色思考块）"""
        try:
            source_map = {
                "prism_mcp": "Prism-RAG",
                "local_faiss": "本地FAISS",
                "local_keyword": "关键词降级",
            }
            src = getattr(self.knowledge_retriever, "last_source", "none")
            count = getattr(self.knowledge_retriever, "last_count", 0)
            mode = getattr(self.knowledge_retriever, "last_mode", "normal")
            rounds = getattr(self.knowledge_retriever, "last_rounds", 0)
            label = source_map.get(src, src)

            if src == "prism_mcp":
                cfg = self.knowledge_retriever._rag_config()
                kb_name = "电话中心库" if str(cfg.get("kb_ids", "3")).strip() == "3" else "指定库"
                if mode == "agent":
                    mode_text = f"Agentic模式·{rounds}轮" if rounds else "Agentic模式"
                else:
                    mode_text = "普通模式"
                return f"[THOUGHT][咨询机器人] 检索来源：{label}（{kb_name}，{mode_text}，命中{count}条）\n"

            if label and label != "none":
                return f"[THOUGHT][咨询机器人] 检索来源：{label}（命中{count}条）\n"
            return ""
        except Exception:
            return ""
    
    # ---------------- Skill 机制 ----------------
    
    def _skill_fragment(self, user_input: str) -> str:
        """命中业务 skill 时返回要注入的指引片段"""
        try:
            return self.skill_manager.get_prompt_fragment(user_input, max_skills=1)
        except Exception as e:
            print(f"⚠️ skill 匹配失败: {e}")
            return ""
    
    # ---------------- 检索 ----------------

    async def _retrieve(self, user_input: str):
        """
        检索入口。

        先看是不是在问具体顾问 —— 这类问题的答案在 technicians 表里（姓名/专长/性别），
        知识库里只有"顾问均持有资格证"这类通用话术，检索永远答不出"张伟擅长什么"。
        命中具体顾问时把结构化资料拼成一条文档一起送进 prompt。

        其余问题走单域知识检索；跨域编排由主调度器的 CompositeOrchestrator 负责。
        """
        docs = []
        advisor_doc = self._advisor_fact_doc(user_input)
        if advisor_doc:
            docs.append(advisor_doc)

        knowledge_docs = await self.knowledge_retriever.search_knowledge(user_input, top_k=3)
        docs.extend(knowledge_docs or [])
        return docs

    @staticmethod
    def _advisor_fact_doc(user_input: str):
        """
        用户问到某位顾问时，把该顾问的真实资料作为一条知识送上。

        数据源是 technicians 表（即顾问管理页的数据），不是知识库 ——
        知识库是静态文档，顾问是实时业务数据。
        """
        try:
            from services.appointment_service import AppointmentService
            all_techs = AppointmentService().get_all_technicians() or []
        except Exception:
            return None
        if not all_techs:
            return None

        text = user_input or ""
        hits = [t for t in all_techs if t.get("name") and t["name"] in text]
        # 只提姓氏（"李顾问"）也算
        if not hits:
            for t in all_techs:
                surname = (t.get("name") or "")[:1]
                if surname and f"{surname}顾问" in text:
                    hits.append(t)

        # 问"有哪些顾问/几位顾问/顾问背景"这类整体性问题
        if not hits and any(k in text for k in ("哪些顾问", "几位顾问", "顾问都有", "顾问团队")):
            hits = all_techs[:10]

        if not hits:
            return None

        lines = ["【顾问资料（来自顾问管理系统，实时数据）】"]
        for t in hits[:5]:
            lines.append(
                f"- {t['name']}（{t.get('gender', '')}）：{t.get('strength', '')}"
            )
        lines.append("以上是系统内的真实顾问资料，回答时请直接引用，不要说'没有相关资料'。")
        return {
            "content": "\n".join(lines),
            "category": "顾问资料",
            "score": 1.0,
            "title": "顾问资料",
            "source": "technicians_table",
        }
    
    async def handle_unrelated_request(self, user_input: str, unrelated_callback, shared_state) -> AsyncGenerator[str, None]:
        """处理与咨询无关的请求"""
        if shared_state:
            from config.constants import StateEnum
            shared_state.value = StateEnum.CLASSIFY
        
        yield self.response_generator.create_unrelated_message()
        
        if unrelated_callback:
            async for token in unrelated_callback(user_input):
                yield token
    
    async def _record_consultation_behavior(self, user_input: str, knowledge_docs: list, session_id: str):
        """记录咨询行为"""
        try:
            from agents.user_behavior_agent import UserBehaviorAgent
            behavior_agent = UserBehaviorAgent()
            
            action_data = {
                'question': user_input,
                'knowledge_docs_used': len(knowledge_docs),
                'categories': list(set(doc.get('category', 'unknown') for doc in knowledge_docs)) if knowledge_docs else []
            }
            
            behavior_agent.record_behavior(
                action_type='consultation',
                action_data=action_data,
                session_id=session_id
            )
            
        except Exception as behavior_error:
            print(f"记录咨询行为失败：{behavior_error}")
