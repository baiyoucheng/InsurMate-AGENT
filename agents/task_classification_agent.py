from dotenv import load_dotenv
from config.model_provider import create_chat_model
from config.constants import SharedState, StateEnum
from .task_classification import (
    TaskClassifier,
    StateManager,
    AgentRouter,
    UnrelatedHandler,
    ClassificationProcessor
)

load_dotenv()


class TaskClassificationAgent:
    """
    任务分类代理主控制器
    
    职责：
    1. 初始化各个分类组件
    2. 提供统一的任务分类接口
    3. 管理与其他Agent的协调
    """
    
    def __init__(self, appointment_agent, consultant_agent, composite_orchestrator=None):
        # 基础设置
        self.appointment_agent = appointment_agent
        self.consultant_agent = consultant_agent
        
        # 初始化LLM
        self.llm = self._initialize_llm()
        
        # 初始化组件
        self.state_manager = StateManager(SharedState())
        self.task_classifier = TaskClassifier(self.llm)
        self.agent_router = AgentRouter(
            appointment_agent, 
            consultant_agent, 
            self.state_manager,
            composite_orchestrator=composite_orchestrator,
        )
        self.unrelated_handler = UnrelatedHandler(self.state_manager)
        self.classification_processor = ClassificationProcessor(
            self.task_classifier,
            self.state_manager,
            self.agent_router,
            self.unrelated_handler
        )
        
        # 设置回调函数
        self._setup_callbacks()
        
        # 保持向后兼容的state属性
        self.state = self.state_manager.state

    def _initialize_llm(self):
        """初始化通用聊天模型"""
        return create_chat_model(temperature=0)
    
    def _setup_callbacks(self):
        """设置Agent的回调函数"""
        if self.appointment_agent and hasattr(self.appointment_agent, 'unrelated_callback'):
            self.appointment_agent.unrelated_callback = self.handle_unrelated
        
        if self.consultant_agent and hasattr(self.consultant_agent, 'set_unrelated_callback'):
            self.consultant_agent.set_unrelated_callback(self.handle_unrelated_async)

    # ===========================================
    # 主要接口方法 - 保持与原版本的兼容性
    # ===========================================
    
    async def classify_task(self, task, session_id: str = "default"):
        """分类任务（向后兼容方法）"""
        return await self.classification_processor.process_task_sync(task, session_id)

    async def classify_task_stream(self, task, session_id: str = "default"):
        """流式分类任务（主要入口）

        session_id 会一路透传到 route_to_composite，供 HistoryWorkerSubAgent 读账本。
        """
        self._last_session_id = session_id
        async for token in self.classification_processor.process_task_stream(task, session_id):
            yield token

    def build_dialogue_context(self, limit: int = 2) -> str:
        """取最近 N 轮对话用于分类器跨轮指代识别（失败返回空串）"""
        try:
            from services.memory_service import MemoryService
            import api.chat_handler as ch
            msgs = MemoryService().get_history(ch.global_session_id, limit=limit * 2)
            lines = [f"[{m['role']}] {(m.get('content') or '')[:120]}" for m in (msgs or [])]
            return chr(10).join(lines)
        except Exception:
            return ""

    async def handle_unrelated(self, user_input):
        """处理无关请求（同步版本）"""
        # 与预约无关的请求应该重新进行分类，而不是直接拒绝
        print(f"[DEBUG] 智能客服转交的请求：{user_input}")

        # 重入保护：一次用户输入最多重分类 1 次，避免
        # 归类→咨询→"不是咨询类"→转回归类→再归类 的无限往返
        if getattr(self, "_unrelated_depth", 0) >= 1:
            # 旧实现这里丢给 UnrelatedHandler，输出固定道歉文案 —— 等于把用户堵死。
            # 专域 Agent 已经把请求退回来一次了，说明两个 LLM 意见不一致；
            # 此时应当在本域继续推进（追问），而不是道歉。
            print("[DEBUG] 重分类已达上限，改为在当前域继续追问（不再道歉）")
            result = ""
            async for token in self.appointment_agent._continue_in_domain(user_input):
                result += token
            return result

        self._unrelated_depth = getattr(self, "_unrelated_depth", 0) + 1
        try:
            result = ""
            async for token in self.classification_processor.process_task_stream(
                user_input, getattr(self, "_last_session_id", "default")
            ):
                result += token
            return result
        finally:
            self._unrelated_depth = getattr(self, "_unrelated_depth", 1) - 1

    async def handle_unrelated_async(self, user_input):
        """处理无关请求（异步流版本）"""
        # 与预约无关的请求应该重新进行分类，而不是直接拒绝
        print(f"[DEBUG] 智能客服转交的请求：{user_input}")

        # 重入保护（同 handle_unrelated）：避免无限往返
        if getattr(self, "_unrelated_depth", 0) >= 1:
            # 咨询域同理：不道歉，改为在本域继续提供帮助
            print("[DEBUG] 重分类已达上限，改为在当前域继续追问（不再道歉）")
            yield ("[REPLY][咨询机器人]我可以继续为您解答保险相关的问题。"
                   "您想了解哪方面？也可以直接告诉我要咨询的险种。\n")
            return

        self._unrelated_depth = getattr(self, "_unrelated_depth", 0) + 1
        try:
            async for token in self.classification_processor.process_task_stream(
                user_input, getattr(self, "_last_session_id", "default")
            ):
                yield token
        finally:
            self._unrelated_depth = getattr(self, "_unrelated_depth", 1) - 1

    # ===========================================
    # 扩展功能方法
    # ===========================================
    
    def get_classification_info(self):
        """获取分类系统信息"""
        return self.classification_processor.get_current_state_info()
    
    def reset_conversation(self):
        """重置对话状态"""
        self.classification_processor.reset_conversation()
    
    def set_business_context(self, service_name: str = "保险服务"):
        """设置业务上下文"""
        self.unrelated_handler.set_business_context(service_name)
