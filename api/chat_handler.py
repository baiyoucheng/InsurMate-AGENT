from agents.task_classification_agent import TaskClassificationAgent
from agents.appointment_agent import AppointmentAgent
from agents.consultant_agent import ConsultantAgent
from services.memory_service import MemoryService
import re
import uuid

# 全局session_id用于单用户场景
global_session_id = str(uuid.uuid4())

# 记忆服务（账本 + 长期记忆 + 两级压缩）
memory_service = MemoryService()


def _build_composite_orchestrator():
    """
    组装跨域编排器（只读并行子 Agent）。

    依赖全部是只读服务；任一依赖缺失时编排器会自行降级，不影响主链路。
    """
    try:
        from agents.composite import CompositeOrchestrator
        from agents.consultant.knowledge_retriever import KnowledgeRetriever
        from services.technician_service import TechnicianService
        from services.appointment_service import AppointmentService
        from agents.appointment.technician_finder import TechnicianFinder
        from config.model_provider import create_chat_model

        return CompositeOrchestrator(
            llm=create_chat_model(temperature=0.3),
            knowledge_retriever=KnowledgeRetriever(),
            technician_service=TechnicianService(),
            appointment_service=AppointmentService(),
            memory_service=memory_service,
            technician_finder=TechnicianFinder(),
        )
    except Exception as e:
        print(f"⚠️ 跨域编排器初始化失败（composite 将降级为咨询）: {e}")
        return None


task_agent = TaskClassificationAgent(
    AppointmentAgent(session_id=global_session_id),
    ConsultantAgent(session_id=global_session_id),
    composite_orchestrator=_build_composite_orchestrator(),
)

# 全局默认用户（单用户场景，后续可参数化）
default_user_id = "default_user"

# 触发长期记忆提取的门控关键词（控制 LLM 调用成本）
# 注意：故意不含"预约成功"——预约记录已经落在 appointments/technicians 表里，
# 属"可从系统状态推导"的信息，不该再进长期记忆（旧实现每笔预约都写一条记忆）。
_MEMORY_TRIGGER_KEYWORDS = (
    "我是", "我要", "我想", "只考虑", "不考虑", "记住", "偏好",
    "孩子", "家人", "预算", "接受不了", "必须", "不要",
)


def _should_extract_memory(user_input: str, assistant_reply: str) -> bool:
    """
    规则门控：只有可能包含"值得长期记住"的信息时才触发 LLM 提取。

    只覆盖用户主动陈述画像/偏好这一种情况。
    （旧实现还有两条：回复含"预约成功"、以及任意长回复——前者是 DB 可推导信息，
      后者等于每轮都触发，两者都已移除。）
    """
    text = user_input or ""
    return any(k in text for k in _MEMORY_TRIGGER_KEYWORDS)


def _strip_tags(text: str) -> str:
    """剥掉 [THOUGHT][x]/[REPLY][x] 标签，得到纯文本回复（用于账本记录）"""
    if not text:
        return ""
    return re.sub(r"\[(?:THOUGHT|REPLY|STATE)\]\[[^\]]*\]", "", text).strip()


def _last_agent(text: str) -> str:
    """从流式文本中取最后出现的机器人名（用于账本标注）"""
    if not text:
        return None
    names = re.findall(r"\[(?:THOUGHT|REPLY)\]\[([^\]]*)\]", text)
    return names[-1] if names else None


async def ProcessUserInput_stream(user_input, state=None, context=None):
    """
    user_input: 用户输入
    state: 当前对话状态（如 None, 'classify', 'appointment', 'query', ...）
    context: 可选，保存多轮对话上下文（如 dict，可存储 agent 的 history 等）
    返回: (reply, next_state, next_context)
    """
    if context is None:
        context = {}

    # 1) 记录用户消息到账本（Transcript）
    try:
        memory_service.conversation.append_message(
            global_session_id, "user", user_input, user_id=default_user_id
        )
    except Exception as e:
        print(f"⚠️ 用户消息入账失败: {e}")

    # 2) 执行主流程，边流式输出边累积完整回复
    #    真实 session_id 一路透传，跨域编排器的 HistoryWorker 依赖它读账本
    collected = []
    async for token in task_agent.classify_task_stream(
        user_input, session_id=global_session_id
    ):
        collected.append(token)
        yield token

    full_text = "".join(collected)

    # 3) 记录机器人回复到账本
    assistant_text = ""
    try:
        assistant_text = _strip_tags(full_text)
        if assistant_text:
            memory_service.conversation.append_message(
                global_session_id, "assistant", assistant_text,
                user_id=default_user_id, agent=_last_agent(full_text)
            )
    except Exception as e:
        print(f"⚠️ 机器人回复入账失败: {e}")

    # 4) 长期记忆提取（规则门控 + 后台异步，不阻塞响应）
    try:
        if assistant_text and _should_extract_memory(user_input, assistant_text):
            import asyncio
            asyncio.create_task(
                memory_service.extract_memories(
                    task_agent.llm, user_input, assistant_text, default_user_id
                )
            )
    except Exception as e:
        print(f"⚠️ 记忆提取调度失败: {e}")

    # 5) 分层压缩检查（异步，避免在运行中的事件循环里撞 run_until_complete）
    #    task_state 传入预约槽位：压缩后用它做"重平衡"，防止压缩把正在办的预约弄丢
    try:
        task_state = None
        try:
            agent = getattr(task_agent.agent_router, "appointment_agent", None)
            raw_state = getattr(agent, "appointment_history", None)
            if isinstance(raw_state, dict):
                task_state = dict(raw_state)
        except Exception:
            task_state = None

        compress_result = await memory_service.maybe_compress(
            task_agent.llm, global_session_id, user_id=default_user_id,
            task_state=task_state,
        )
        # 只在真的压缩成功时提示，且带上 token 下降比例（旧实现每轮都刷）
        if compress_result.get("autocompact") or compress_result.get("collapse"):
            drop = compress_result.get("drop_pct", 0.0)
            yield (f"\n\n[THOUGHT][归类机器人] 已压缩历史对话"
                   f"（token 下降 {drop}%）\n")
        if compress_result.get("rebalance"):
            yield f"[THOUGHT][归类机器人] {compress_result['rebalance']}\n"
    except Exception as e:
        print(f"⚠️ 压缩检查失败: {e}")
