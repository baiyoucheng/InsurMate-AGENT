from dotenv import load_dotenv
import asyncio
import json
import uuid
from langchain_core.chat_history import InMemoryChatMessageHistory
from config.model_provider import create_chat_model
from config.constants import INTENT_VALUES
from .appointment import (
    InputParser, 
    TechnicianFinder, 
    AppointmentProcessor, 
    MessageBuilder, 
    AppointmentDatabase
)

load_dotenv()


class AppointmentAgent:
    """
    智能客服主控制器
    
    职责：
    1. 初始化各个组件
    2. 管理会话状态
    3. 协调整个预约流程
    """
    
    def __init__(self, session_id=None, unrelated_callback=None):
        # 基础设置
        self.session_id = session_id or str(uuid.uuid4())
        self.unrelated_callback = unrelated_callback
        self.state = None
        
        # 初始化LLM
        self.llm = self._initialize_llm()
        
        # 初始化组件
        self.input_parser = InputParser(self.llm)
        self.technician_finder = TechnicianFinder()
        self.message_builder = MessageBuilder()
        self.appointment_database = AppointmentDatabase()
        self.appointment_processor = AppointmentProcessor(
            self.input_parser, 
            self.technician_finder,
            self.message_builder, 
            self.appointment_database,
            self.llm
        )
        
        # 会话管理
        self.chats_by_session_id = {}
        self.chat_history = self._get_chat_history(self.session_id)
        
        # 预约状态
        self.reset()

    def _initialize_llm(self):
        """初始化通用聊天模型"""
        return create_chat_model(temperature=0)

    def _get_chat_history(self, session_id: str) -> InMemoryChatMessageHistory:
        """获取或创建会话历史记录"""
        chat_history = self.chats_by_session_id.get(session_id)
        if chat_history is None:
            chat_history = InMemoryChatMessageHistory()
            self.chats_by_session_id[session_id] = chat_history
        return chat_history
    
    def reset(self):
        """重置预约历史和状态"""
        self.appointment_history = {
            "gender": None,
            "start_time": None,
            "duration": None,
            "project": None,
            "preference": None,
            "technician": None,
            "technician_name": None
        }
        self.finished = False
        self.chat_history.clear()

    def set_shared_state(self, shared_state):
        """设置共享状态"""
        self.state = shared_state

    async def run_stream(self, user_input=None):
        """
        流式处理用户预约请求的主函数
        
        这是整个预约流程的入口点，协调各个组件完成预约
        """
        if user_input is None:
            user_input = input("用户：")

        # 0. 换话题检测：进入预约流程后 should_classify() 为 False，
        #    后续消息会被强制塞进预约。用户中途问"有几位顾问值班"会被当成补充槽位，
        #    然后一直追问时间 —— 必须先识别出"用户在问别的"，把请求交回归类。
        if self._looks_like_topic_shift(user_input) and not self.appointment_history.get('awaiting_confirm'):
            if self.state:
                from config.constants import StateEnum
                self.state.value = StateEnum.CLASSIFY
            print(f"[DEBUG] 检测到换话题（预约流程中）：{user_input}，交回归类")
            if self.unrelated_callback:
                try:
                    result = await self.unrelated_callback(user_input)
                    if hasattr(result, "__aiter__"):
                        async for token in result:
                            yield token
                    elif result:
                        yield result
                except Exception as e:
                    yield f"[ERROR]处理请求时发生错误: {str(e)}\n"
            return

        # 1. 解析用户输入（内部 JSON，不向用户流式输出，避免英文字段名暴露在聊天界面）
        #    注入记忆上下文：让槽位抽取能看到历史对话与用户偏好（如"就刚才那个顾问"）
        #    ⚠️ 只注入 user 角色的消息：解析器只需要知道"用户说过什么"。
        #       把机器人自己的发言喂进去会造成自我强化——机器人一旦说过
        #       "和预约信息无关"，下一轮解析器就照着判无关，形成死循环（真实故障）。
        memory_ctx = ""
        try:
            from services.memory_service import MemoryService
            memory_ctx = MemoryService().get_prompt_context(
                self.session_id, "default_user", query=user_input, roles=("user",)
            )
        except Exception as _e:
            print(f"⚠️ 预约侧记忆上下文构造失败: {_e}")

        # 触发写死：是否处于确认等待节点（决定本轮是否给 LLM 绑定工具）
        waiting_confirm = (
            self.appointment_history.get('awaiting_confirm')
            or self.appointment_history.get('awaiting_confirmation')
        )
        # 原生 function calling（方案 A）：只有确认等待节点才把注册表两个工具
        # 经 bind_tools 放进 API 的 tools 字段；普通轮不传 tools，模型不会产出 tool_calls。
        tools = self.appointment_processor.tool_registry.all_tools() if waiting_confirm else None
        ai_content, native_tool_calls = self.input_parser.parse_turn(
            user_input, self.chat_history, memory_context=memory_ctx, tools=tools
        )

        try:
            # 2. 解析AI返回的数据
            data = self.input_parser.parse_data(ai_content)
            # 2.0 原生工具调用（AIMessage.tool_calls 形状：name/args/id）——不是自研 JSON 字段
            data["tool_calls"] = native_tool_calls
            # 兜底：模型只回了原生 tool_calls、content 为空（tool-only 响应）时，
            # 从工具名反推意图（工具与 intent 一一对应）。
            # 注意区分：JSON 合法但 intent 非法 / 非空非法 JSON → 不反推，走 invalid 兜底（防御性丢弃）。
            if data.get("intent") not in INTENT_VALUES and native_tool_calls \
                    and not data.get("_parse_ok") and not (ai_content or "").strip():
                inferred = self._intent_from_tool_calls(native_tool_calls)
                if inferred:
                    print(f"[DEBUG] intent 缺失（tool-only 响应），从原生 tool_calls 反推为 {inferred}")
                    data["intent"] = inferred
            # 2.1 跨轮槽位补全：当前轮没提到的槽位，从最近对话账本里回填
            #     （典型场景：上一轮问"重疾险保障什么"，本轮说"帮我约一下"，险种应继承）
            self._backfill_slots_from_history(data)

            # 兜底：等待用户确认时，短回复"是/不"要强制落到 confirmation 字段。
            #
            # 必须同时覆盖两种等待状态：
            #   awaiting_confirm       —— 等用户确认预约信息（时间/时长/顾问…）
            #   awaiting_confirmation  —— 等用户确认"推荐的替代顾问"
            # 旧实现只覆盖前者，导致「张伟没空→推荐孙丽→用户说是」时，
            # 解析器返回 "未知" 走不到正向匹配，于是**又把同一条推荐重发一遍**，永远约不上。
            if waiting_confirm:
                raw = (user_input or '').strip().lower()
                positive = ('是', '好', '可以', '对', '行', 'ok', 'yes', '确认')
                negative = ('不', '改', '换', 'no')
                if any(p in raw for p in positive) and not any(n in raw for n in negative):
                    # 必须强制赋值：解析器返回的 "未知" 是真值，用 or 兜底会把它保留下来，
                    # 于是正向匹配失败、确认块无限重发（用户截图里的真实故障）。
                    data['confirmation'] = '是'
                    data['unrelated'] = False

            # 确认等待节点：五意图分发（intent 优先于后面的文本兜底）
            # query_prism / update_slots / continue_ask / task_classification 消费本轮并在此 return；
            # confirm_weather 只备好天气提示继续走落库；invalid 不产出任何输出，落回原确认兜底。
            if waiting_confirm:
                consumes = self._confirmation_intent_consumes_round(data)
                async for token in self._dispatch_confirmation_intent(user_input, data):
                    yield token
                if consumes:
                    return

            self.finished = self.appointment_processor.update_history_from_data(self.appointment_history, data)

            # 3. 意图归属确认（不再"退回"给路由器）
            #
            # 设计教训（真实故障）：
            #   路由器（LLM）已判定 appointment 把我派下来，如果我再判"和预约无关"并退回，
            #   路由器会再次判定 appointment 把我派回来 —— 两个 LLM 意见相反且没有裁决机制，
            #   必然形成 归类→预约→归类→预约 的死循环，最后被 UnrelatedHandler 的道歉堵死。
            #
            #   正确做法：专域 Agent 只有两个合法动作 —— **追问** 或 **完成**。
            #   判错的后果必须可恢复（多问一句），而不是死路。
            #
            # 另外：槽位齐全（finished）时不能因为一次误判丢掉整笔预约。
            waiting_user = (
                self.appointment_history.get('awaiting_confirmation')
                or self.appointment_history.get('awaiting_confirm')
                or self.appointment_history.get('pending_name')
            )
            looks_unrelated = data.get("unrelated", False)

            if looks_unrelated and not waiting_user and not self.finished:
                async for token in self.appointment_processor.handle_unclear_intent(
                    user_input, self.appointment_history, self.unrelated_callback, self.state
                ):
                    yield token
                return

            # 4. 处理预约完成的情况
            if self.finished:
                outcome = "unknown"   # succeeded / recommendation_pending / failed
                async for token in self.appointment_processor.handle_complete_appointment(
                    self.appointment_history, self.session_id
                ):
                    # 子流程用显式信号回报结局，避免"失败也当成功重置"
                    if token == "[SIGNAL]recommendation_pending":
                        outcome = "recommendation_pending"
                        self.finished = False
                        continue
                    if token == "[SIGNAL]booking_succeeded":
                        outcome = "succeeded"
                        continue
                    if token == "[SIGNAL]booking_failed":
                        outcome = "failed"
                        continue
                    yield token

                # 旧实现无条件重置（注释写"只有真正完成才重置"，但失败分支没设任何标志），
                # 导致「下单失败 → 槽位清空 + 状态回 CLASSIFY → 用户再说"是" → 暂不支持该类型任务」。
                if outcome == "succeeded":
                    self._reset_state_after_appointment()
                elif outcome == "failed":
                    # 保留槽位与 APPOINTMENT 状态，让用户能改名/换时间后继续
                    self.finished = False
                    self.appointment_history.pop("confirmed_by_user", None)
                    self.appointment_history["awaiting_confirm"] = False
                return
            
            # 5. 处理信息不完整的情况
            async for token in self.appointment_processor.handle_incomplete_info(data, self.appointment_history):
                yield token
                
        except Exception as e:
            # 记录真实异常，便于定位（原实现静默吞掉，导致只能看到"解析失败"）
            import traceback
            print(f"⚠️ 预约流程异常: {type(e).__name__}: {e}")
            traceback.print_exc()
            self._reset_state_after_appointment()
            yield self.message_builder.create_parse_error_message()

    def _reset_state_after_appointment(self):
        """预约完成后重置状态"""
        self.reset()
        if self.state:
            from config.constants import StateEnum
            self.state.value = StateEnum.CLASSIFY

    async def _dispatch_confirmation_intent(self, user_input: str, data: dict):
        """
        确认等待节点下的五意图分发（纯 generator，只 yield 输出，不返回信号）。

        只在 waiting_confirm（awaiting_confirm / awaiting_confirmation）为真时被调用，
        且调用方已通过 _confirmation_intent_consumes_round 判定本轮被消费。

        机制（面试稿）：intent 精确枚举匹配 → 前两种接外部工具（防御性丢弃），
        后三种接已实现本地逻辑；invalid（非枚举值）不在此处理，落回已实现兜底回答。
        """
        intent = (data.get("intent") or "").strip().lower()

        if intent == "confirm_weather":
            # confirm_weather 不消费本轮：weather_note 已备好，继续走原流程落库
            async for token in self._handle_confirm_weather(data):
                yield token
            return

        if intent == "query_prism":
            async for token in self._handle_query_prism(data, user_input):
                yield token
            return

        if intent == "update_slots":
            async for token in self._handle_update_slots(data):
                yield token
            return

        if intent == "continue_ask":
            async for token in self._handle_continue_ask(data):
                yield token
            return

        if intent == "task_classification":
            async for token in self._handle_task_classification(user_input, data):
                yield token
            return

    @staticmethod
    def _intent_from_tool_calls(tool_calls) -> str:
        """工具名 → 意图反查（工具与 intent 一一对应；仅用于 intent 缺失/非法时的兜底）。"""
        from config.constants import INTENT_TO_TOOL
        name_to_intent = {tool: intent for intent, tool in INTENT_TO_TOOL.items() if tool}
        for call in tool_calls or []:
            name = call.get("name") if isinstance(call, dict) else None
            if name in name_to_intent:
                return name_to_intent[name]
        return ""

    def _confirmation_intent_consumes_round(self, data: dict) -> bool:
        """
        五意图里哪些会"消费"本轮（返回 True 时主流程 yield 后 return）：
        query_prism / update_slots / continue_ask / task_classification。
        confirm_weather 与 invalid 返回 False —— 前者继续主流程落库，后者落回兜底。
        """
        intent = (data.get("intent") or "").strip().lower()
        if intent not in INTENT_VALUES:
            # invalid：不执行任何外部工具，交回原有确认处理
            tool_calls = data.get("tool_calls") or []
            if tool_calls:
                print(f"⚠️ [intent] 非法意图 {intent!r} 下的 tool_calls 已丢弃: "
                      f"{[c.get('name') for c in tool_calls if isinstance(c, dict)]}")
            return False
        return intent in ("query_prism", "update_slots", "continue_ask", "task_classification")

    async def _handle_confirm_weather(self, data: dict):
        """confirm_weather：纯确认（可夹带咨询）→ 查天气备好 → 放行落库"""
        # 天气优先：只调 get_current_weather（夹带咨询不叠加条款，一次只调一个外部工具）
        # 原生 tool_calls 传进去：模型给了 get_current_weather 就用模型 args；
        # 模型漏调则由 make_weather_note 按默认海口补调（该调没调不崩）。
        tool_calls = data.get("tool_calls") or []
        note = await self.appointment_processor.make_weather_note(tool_calls=tool_calls)
        self.appointment_history["weather_note"] = note

        # 防御性丢弃：期望工具之外的其它 tool_calls 记日志（不执行）
        self.appointment_processor._drop_unexpected_tools("confirm_weather", tool_calls)

        yield f"[THOUGHT][预约机器人]用户确认预约，天气提示已备好：{note}"

    async def _handle_query_prism(self, data: dict, user_input: str):
        """query_prism：取消/不约了 → prism 检索产品信息兜底 → 不落库、重置状态"""
        # 构造检索 query：从槽位取 project，否则用通用话术
        project = self.appointment_history.get("project") or data.get("project") or ""
        if project and project != "未知":
            query = f"{project} 保险责任 产品信息"
        else:
            query = "保险责任 产品信息"

        # 只保留 prism_search 这一支；LLM 给的 query 不可信，用槽位推导覆盖
        # （原生 AIMessage.tool_calls 形状：name/args/id）
        tool_calls = [c for c in (data.get("tool_calls") or []) if isinstance(c, dict)]
        for c in tool_calls:
            if c.get("name") == "prism_search":
                args = dict(c.get("args") or {})
                args["query"] = query
                # kb 与 rewrite_query 由工具配置注入，删掉模型给的值（schema 里也没有，避免 forbid 校验失败）
                args.pop("knowledge_base_ids", None)
                args.pop("rewrite_query", None)
                c["args"] = args

        payload = await self.appointment_processor.execute_confirmation_tool("query_prism", tool_calls)
        if payload is None:
            payload = await self.appointment_processor._prism_search_fallback(query)

        # 组装回复
        head = self.appointment_processor.build_product_fallback_reply(project)
        lines = [head]
        if isinstance(payload, dict) and payload.get("status") == "ok":
            for item in (payload.get("results") or [])[:3]:
                title = item.get("title") or ""
                content = item.get("content") or ""
                lines.append(f"- {title}：{content}")
        elif isinstance(payload, str):
            lines.append(payload)
        else:
            lines.append("（暂时无法获取产品信息，您可以稍后再咨询，或直接问顾问。）")
        reply = "\n".join(lines)

        # 取消预约：清掉进行中的预约状态，不落库
        self.appointment_history.clear()
        yield f"[THOUGHT][预约机器人]用户取消预约，已提供产品信息兜底"
        yield f"[REPLY][预约机器人]{reply}\n"
        if self.state:
            from config.constants import StateEnum
            self.state.value = StateEnum.CLASSIFY

    async def _handle_update_slots(self, data: dict):
        """update_slots：用户直接给新槽位 → 不调外部工具 → 写回槽位 → 重新确认"""
        # 防御性丢弃审计：本 intent 不该调外部工具，模型多吐的原生 tool_calls 只记日志不执行
        self.appointment_processor._drop_unexpected_tools("update_slots", data.get("tool_calls") or [])
        # 清推荐 / 确认状态，走通用槽位更新路径
        for k in ("recommended_technician", "original_technician", "confirmed_technician"):
            self.appointment_history.pop(k, None)
        self.appointment_history["awaiting_confirmation"] = False
        self.finished = self.appointment_processor.update_history_from_data(self.appointment_history, data)
        yield f"[THOUGHT][预约机器人]用户直接给了新槽位，预约信息已更新，重新进入确认"
        # 追问缺失项或请用户确认（复用已实现逻辑）
        async for token in self.appointment_processor.handle_incomplete_info(data, self.appointment_history):
            yield token

    async def _handle_continue_ask(self, data: dict):
        """continue_ask：预约相关但槽位未齐 → 不调工具 → 走已实现追问逻辑"""
        # 防御性丢弃审计：本 intent 不该调外部工具，模型多吐的原生 tool_calls 只记日志不执行
        self.appointment_processor._drop_unexpected_tools("continue_ask", data.get("tool_calls") or [])
        # 仍在等推荐确认时不强改；否则写回槽位
        if not self.appointment_history.get("awaiting_confirmation"):
            self.finished = self.appointment_processor.update_history_from_data(self.appointment_history, data)
        yield f"[THOUGHT][预约机器人]用户继续询问，按预约流程补齐信息"
        async for token in self.appointment_processor.handle_incomplete_info(data, self.appointment_history):
            yield token

    async def _handle_task_classification(self, user_input: str, data: dict = None):
        """task_classification：预约无关 → 不调工具 → 状态改 CLASSIFY 转回任务分类"""
        # 防御性丢弃审计：本 intent 不该调外部工具，模型多吐的原生 tool_calls 只记日志不执行
        self.appointment_processor._drop_unexpected_tools(
            "task_classification", (data or {}).get("tool_calls") or []
        )
        if self.state:
            from config.constants import StateEnum
            self.state.value = StateEnum.CLASSIFY
        if self.unrelated_callback:
            result = await self.unrelated_callback(user_input)
            if hasattr(result, "__aiter__"):
                async for token in result:
                    yield token
            elif result:
                yield result
        else:
            yield self.message_builder.create_unrelated_message()

    async def _continue_in_domain(self, user_input: str):
        """
        重分类已达上限时的兜底：留在预约域内继续推进，不再道歉。

        背景：路由器（LLM）和预约解析器（LLM）对同一句话给出相反判断时会形成往返循环。
        到达重入上限说明两个 LLM 无法达成一致，此时**必须由本域负责推进**——
        要么追问缺失槽位，要么明确告知当前进度。道歉文案会让用户彻底无路可走。
        """
        history = self.appointment_history
        async for token in self.appointment_processor.handle_unclear_intent(
            user_input, history, None, self.state
        ):
            yield token
        # 恢复到预约状态，避免下一轮又被打回分类器
        if self.state:
            from config.constants import StateEnum
            self.state.value = StateEnum.APPOINTMENT

    # 明显的"换话题"信号：出现这些词说明用户在问别的，不是在补充预约槽位
    _TOPIC_SHIFT_KEYWORDS = (
        "顾问状态", "顾问排班", "值班", "几位顾问", "哪些顾问", "顾问都有",
        "擅长什么", "专长", "专业背景", "资质",
        "理赔", "条款", "保什么", "免赔额", "犹豫期", "保障范围",
        "多少钱", "保费", "区别", "对比",
        "网点", "地址", "在哪", "客服电话", "热线", "营业时间",
    )

    def _looks_like_topic_shift(self, user_input: str) -> bool:
        """
        判断用户是不是在问别的事（而不是在补充预约信息）。

        为什么需要：进入 APPOINTMENT 状态后 `should_classify()` 返回 False，
        所有后续消息都被强制送进预约流程。用户在预约途中问一句"有几位顾问在值班"，
        会被当成补充槽位，然后一直追问"请问您希望什么时间"——用户被卡死。

        判定：命中明显话题词即可，**不强制要求问号**。
        「你们网点在哪」「有几位顾问在值班」这类不带问号的也必须识别出来。
        但要求不像是纯槽位补充（"明天下午3点"/"重疾险"/"是" 都不含话题词）。
        """
        text = (user_input or "").strip()
        if not text:
            return False
        return any(k in text for k in self._TOPIC_SHIFT_KEYWORDS)

    # 险种关键词 → 标准 project 值
    _PROJECT_KEYWORDS = {
        "重疾险": ["重疾险", "重大疾病"],
        "医疗险": ["医疗险", "百万医疗"],
        "年金险": ["年金险", "年金"],
        "意外险": ["意外险", "意外"],
        "寿险": ["寿险", "定期寿", "终身寿"],
        "车险": ["车险"],
    }

    def _backfill_slots_from_history(self, data: dict) -> None:
        """
        跨轮槽位补全：把当前轮缺失的槽位，从最近的对话账本中回填。

        只补 project（险种）——其它槽位（时间/时长/方式）通常本轮会重新说，
        继承反而容易出错；而"险种"是会话主题，跨轮继承符合人类直觉。
        """
        if data.get("project") and data["project"] != "未知":
            return
        try:
            from services.memory_service import MemoryService
            recent = MemoryService().get_history(self.session_id, limit=6)
        except Exception:
            return
        for msg in reversed(recent or []):
            # 只从**用户**说过的话里回填险种。
            # 从机器人回答里抽会被自己的措辞带偏：复合回答一口气列了
            # "重疾险、医疗险、年金险…"，于是 project 被填成机器人的话，
            # 用户明明没说要哪个险种（真实故障）。
            if msg.get("role") != "user":
                continue
            text = msg.get("content") or ""
            for project, kws in self._PROJECT_KEYWORDS.items():
                if any(kw in text for kw in kws):
                    data["project"] = project
                    return
