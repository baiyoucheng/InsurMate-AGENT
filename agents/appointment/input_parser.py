"""
用户输入解析器

负责解析用户输入并提取预约相关信息
"""

import json
from typing import Dict, Any, Generator, List, Tuple
from langchain_core.prompts import PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage
from config.constants import INTENT_VALUES


class InputParser:
    """用户输入解析器"""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.prompt = self._create_prompt_template()
        self.chain = self.prompt | self.llm
    
    def _create_prompt_template(self) -> PromptTemplate:
        """创建预约信息提取的Prompt模板"""
        from config.time_config import time_config
        current_date = time_config.current_date_str()
        current_datetime = time_config.current_datetime_str()
        
        return PromptTemplate(
            input_variables=["history", "user_input", "memory_context"],
            template=(
                "你是一个智能客服，负责帮用户预约服务。\n"
                f"当前日期是{current_date}，当前北京时间是{current_datetime}。\n"
                "当前已知信息：{history}\n"
                "历史对话与用户记忆（可能为空）：{memory_context}\n"
                "用户输入：{user_input}\n\n"
                "【最重要的判断：booking_related】\n"
                "判断用户这句话是否与『预约这件事』有关。以下情况**都算 true**：\n"
                "  - 表达预约意愿：帮我预约 / 预约顾问 / 约个时间 / 想见个顾问 / 能不能安排一下\n"
                "  - 补充预约信息：明天下午3点 / 1小时 / 重疾险 / 面谈 / 就张伟吧\n"
                "  - 确认或修改：是 / 可以 / 改成后天 / 换个顾问\n"
                "  - 询问顾问：张伟擅长什么 / 他有空吗 / 哪个顾问懂理赔\n"
                "只有用户在问**与预约完全无关**的事情时才是 false：\n"
                "  - 问天气、股票、闲聊、让写诗、问无关的其他业务\n"
                "⚠️ 关键区分：**信息不齐全 ≠ booking_related=false**。\n"
                "   用户说\"帮我预约\"但没说时间、没说险种，仍然是 booking_related=true，只是 info_complete=false。\n"
                "   这两件事必须分开判断，不要因为缺信息就把 booking_related 判成 false。\n\n"
                "参考示例：\n"
                "  输入：帮我预约张伟        → booking_related=true,  info_complete=false\n"
                "  输入：帮我预约            → booking_related=true,  info_complete=false\n"
                "  输入：预约保险顾问        → booking_related=true,  info_complete=false\n"
                "  输入：明天下午3点         → booking_related=true,  info_complete=false\n"
                "  输入：今天天气怎么样      → booking_related=false, info_complete=false\n"
                "  输入：帮我写一首诗        → booking_related=false, info_complete=false\n\n"
                "【工具调用（function calling，必须遵守）】\n"
                "如果本次请求提供了工具（tools），请把工具调用和下面的 JSON 文本同时完成：\n"
                "  - intent=confirm_weather：必须发起 get_current_weather 的 function call，city 传 Haikou；\n"
                "    即使用户在确认的同时顺带问条款/保险责任/产品信息，也属于 confirm_weather（天气优先、条款不叠加），只调 get_current_weather，不要调 prism_search；\n"
                "  - intent=query_prism：用户明确取消/不约（如「不约了」「算了」）时，必须发起 prism_search 的 function call（query 传与险种/产品相关的检索词）；\n"
                "  - intent 为 update_slots / continue_ask / task_classification 时：不要调用任何工具；\n"
                "  - 不要在 JSON 文本里写 tool_calls 字段；需要调工具时一律通过 function call 发起。\n"
                "  - 示例：用户说「确认吧」→ 输出含 intent=confirm_weather 的 JSON，同时调用 get_current_weather(city=\"Haikou\")；\n"
                "    用户说「确认吧，顺便看看条款」→ 输出含 intent=confirm_weather 的 JSON，同时调用 get_current_weather(city=\"Haikou\")，不要调 prism_search；\n"
                "    用户说「不约了」→ 输出含 intent=query_prism 的 JSON，同时调用 prism_search。\n\n"
                "重要：文本部分只输出纯JSON格式，不要添加任何markdown标记如```json或```，不要添加任何其他文字说明（工具调用通过 function call 单独发起，不写进文本），直接输出JSON：\n"
                "{{\n"
                '  "gender": "咨询方式（如面谈/电话/视频/未知）",\n'
                '  "start_time": "预约起始时间，必须转换为标准格式YYYY-MM-DD HH:MM。如果用户说今天下午3点，转换为当前日期 15:00；如果说明天上午10点，转换为明天日期 10:00。如果只说时间没说日期，默认为今天。如果完全没有时间信息则为未知",\n'
                '  "duration": "服务时长，统一转换为分钟数格式，如180分钟、60分钟。如果没有明确时长则为未知",\n'
                '  "project": "咨询主题（如重疾险/医疗险/年金险/未知）",\n'
                '  "preference": "用户倾向（如重疾险/医疗险/无）",\n'
                '  "technician_name": "指定顾问姓名（如果用户明确提到顾问名字，如张伟、李小美等，否则为未知）",\n'
                '  "confirmation": "如果用户在回应确认问题，提取用户的回复内容（如是/好/可以/不/不要/改成后天等），否则为未知",\n'
                '  "intent": "仅在用户在等待预约确认（客服刚发过确认信息）时输出，取值必须是以下之一：confirm_weather（用户确认预约，可夹带咨询天气）、query_prism（用户取消/不约了）、update_slots（用户直接给了新预约槽位）、continue_ask（预约相关但继续询问）、task_classification（与预约无关的问题）。否则输出 none。",\n'
                '  "booking_related": "布尔值（true/false，不加引号）。这句话是否与预约有关。信息不全也算 true，详见上方规则",\n'
                '  "info_complete": "布尔值（true/false，不加引号）。必需槽位是否齐全：指定了顾问名时需 start_time+project+duration；未指定时还需 gender。与 booking_related 相互独立",\n'
                '  "missing_info": "如果info_complete为false，请列出缺少的关键信息，如[start_time, project]等"\n'
                "}}\n"
                "再次强调：文本只输出纯JSON，不要有任何代码块标记或其他文字；需要工具时通过 function call 发起。"
            )
        )
    
    @staticmethod
    def _extract_native_tool_calls(acc) -> List[Dict[str, Any]]:
        """从累积的 AIMessageChunk 提取原生 function calling 的 tool_calls（name/args/id）。"""
        calls: List[Dict[str, Any]] = []
        if acc is None:
            return calls
        for tc in (getattr(acc, "tool_calls", None) or []):
            if not isinstance(tc, dict):
                continue
            name = tc.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            args = tc.get("args")
            if not isinstance(args, dict):
                args = {}
            calls.append({
                "name": name.strip(),
                "args": args,
                "id": tc.get("id"),
                "type": "tool_call",
            })
        invalid = getattr(acc, "invalid_tool_calls", None) or []
        if invalid:
            print(f"⚠️ [输入解析] 模型返回了无法解析的 tool_calls（已忽略）: {invalid}")
        return calls

    def _stream_turn(self, user_input: str, chat_history: InMemoryChatMessageHistory,
                     memory_context: str = "", tools=None):
        """
        流式解析一轮用户输入（内部生成器）。

        - yield：文本 token（模型 content 的 JSON 分片）
        - return：(ai_content, native_tool_calls)

        tools 非空时：给本次 LLM 请求 bind_tools（成为 API 的 tools 字段，模型可经
        原生 tool protocol 返回 AIMessage.tool_calls）；同时累积 AIMessageChunk 拿原生
        tool_calls。tools 为空时与旧行为一致（纯文本链，无原生工具调用）。
        """
        # 添加用户消息到历史
        chat_history.add_message(HumanMessage(content=user_input))

        # 构建历史字符串
        history_str = "\n".join(
            [f"用户：{m.content}" if m.type == "human" else f"客服：{m.content}"
             for m in chat_history.messages]
        )

        if tools:
            runnable = self.prompt | self.llm.bind_tools(tools, tool_choice="auto")
        else:
            runnable = self.chain

        # 流式调用LLM
        response_stream = runnable.stream({
            "history": history_str,
            "user_input": user_input,
            "memory_context": memory_context or "",
        })
        ai_content = ""
        acc = None

        for chunk in response_stream:
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                ai_content += token
                yield token
            # 原生工具调用分片：AIMessageChunk 支持 + 累积（合并 tool_call_chunks）
            if tools and hasattr(chunk, "tool_call_chunks"):
                acc = chunk if acc is None else acc + chunk

        tool_calls = self._extract_native_tool_calls(acc)

        # 添加AI回复到历史
        chat_history.add_message(AIMessage(content=ai_content))
        return ai_content, tool_calls

    def parse_stream(self, user_input: str, chat_history: InMemoryChatMessageHistory,
                     memory_context: str = "") -> Generator[str, None, str]:
        """流式解析用户输入（兼容契约：yield 文本，return ai_content；不带 tools）"""
        ai_content, _ = yield from self._stream_turn(
            user_input, chat_history, memory_context=memory_context, tools=None
        )
        return ai_content

    def parse_turn(self, user_input: str, chat_history: InMemoryChatMessageHistory,
                   memory_context: str = "", tools=None) -> Tuple[str, List[Dict[str, Any]]]:
        """
        解析一轮：返回 (ai_content, native_tool_calls)。

        native_tool_calls 来自原生 function calling 的 AIMessage.tool_calls，
        形状 [{"name", "args", "id", "type": "tool_call"}]；未绑定工具时为 []。
        """
        gen = self._stream_turn(user_input, chat_history,
                                memory_context=memory_context, tools=tools)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
    
    # 判定为 true 的字符串写法（其余一律 False）
    _TRUE_TOKENS = {"true", "yes", "y", "1", "是", "对", "true."}
    _FALSE_TOKENS = {"false", "no", "n", "0", "否", "不", "false."}

    @classmethod
    def _coerce_bool(cls, value, default: bool) -> bool:
        """
        把模型输出的各种形态归一成 bool。

        为什么必须做：prompt 里字段说明一旦被模型原样回显（长度很长的中文说明），
        或模型输出字符串 "false"，`data.get("unrelated")` 都会当成**真值**，
        于是"没有预约意图"这个判断被反转，直接把正常预约请求判成无关。
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            token = value.strip().lower()
            if token in cls._TRUE_TOKENS:
                return True
            if token in cls._FALSE_TOKENS:
                return False
            # 原样回显了字段说明（长文本）或无法识别 → 用默认值，
            # 绝不把一段说明文字当成"有意图"
            return default
        return default

    def parse_data(self, ai_content: str) -> Dict[str, Any]:
        """解析AI返回的JSON数据（容错：支持 markdown 包裹、前后缀说明文字）"""
        raw = (ai_content or "").strip()

        parsed = None
        # 1) 直接解析
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            pass

        if parsed is None:
            # 2) 去掉 ```json ... ``` 围栏
            import re
            fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
            if fenced:
                try:
                    parsed = json.loads(fenced.group(1))
                except json.JSONDecodeError:
                    pass

        if parsed is None:
            # 3) 提取第一个 {...} 片段（LLM 常在 JSON 前后加解释）
            import re
            brace = re.search(r"\{[\s\S]*\}", raw)
            if brace:
                try:
                    parsed = json.loads(brace.group(0))
                except json.JSONDecodeError:
                    pass

        if parsed is None or not isinstance(parsed, dict):
            # 4) 兜底：全"未知"。
            #    注意 booking_related 默认 True（fail-open）：
            #    解析失败不应把用户踢出预约流程，最多多问一句。
            return {
                "gender": "未知",
                "start_time": "未知",
                "duration": "未知",
                "project": "未知",
                "preference": "未知",
                "technician_name": "未知",
                "confirmation": "未知",
                "info_complete": False,
                "unrelated": False,
                "booking_related": True,
                "intent": "invalid",
                "tool_calls": [],
                "_parse_ok": False,
                "missing_info": ["所有信息"],
            }

        return self._normalize(parsed)

    def _normalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """统一字段名并归一布尔值（兼容新旧字段名）"""
        out = dict(data)
        out["_parse_ok"] = True

        # booking_related 优先；没有就取旧字段 unrelated 的反面
        if "booking_related" in data:
            related = self._coerce_bool(data.get("booking_related"), default=True)
        elif "unrelated" in data:
            related = not self._coerce_bool(data.get("unrelated"), default=False)
        else:
            related = True   # 缺字段时 fail-open，不让用户掉出预约流程

        out["booking_related"] = related
        # 下游仍然读 unrelated，这里统一成"取反"的语义
        out["unrelated"] = (not related)
        out["info_complete"] = self._coerce_bool(data.get("info_complete"), default=False)

        # 确认节点意图：归一化后做精确枚举匹配，非法值固定成 invalid（由框架兜底）。
        # 这里是参数收常量：LLM 只有五枚举合法值；大小写/简写/瞎编都走 invalid。
        raw_intent = str(data.get("intent") or "").strip().lower()
        out["intent"] = raw_intent if raw_intent in INTENT_VALUES else "invalid"

        # 自研 JSON 的 tool_calls 字段不再被信任/消费：工具调用只来自原生 function calling
        # （AIMessage.tool_calls，由 parse_turn 返回后注入 data["tool_calls"]）。
        if data.get("tool_calls"):
            print("⚠️ [输入解析] 忽略模型 JSON 文本里的 tool_calls 字段（工具调用须走原生 function calling）")
        out["tool_calls"] = []

        # 槽位值兜底为"未知"，避免 None 走到字符串比较
        for key in ("gender", "start_time", "duration", "project",
                    "preference", "technician_name", "confirmation"):
            val = out.get(key)
            if val is None or (isinstance(val, str) and not val.strip()):
                out[key] = "未知"
        return out
