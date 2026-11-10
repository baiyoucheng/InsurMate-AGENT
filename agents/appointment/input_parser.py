"""
用户输入解析器

负责解析用户输入并提取预约相关信息
"""

import json
from typing import Dict, Any, Generator
from langchain_core.prompts import PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage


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
                "重要：请你只输出纯JSON格式，不要添加任何markdown标记如```json或```，不要添加任何其他文字说明，直接输出JSON：\n"
                "{{\n"
                '  "gender": "咨询方式（如面谈/电话/视频/未知）",\n'
                '  "start_time": "预约起始时间，必须转换为标准格式YYYY-MM-DD HH:MM。如果用户说今天下午3点，转换为当前日期 15:00；如果说明天上午10点，转换为明天日期 10:00。如果只说时间没说日期，默认为今天。如果完全没有时间信息则为未知",\n'
                '  "duration": "服务时长，统一转换为分钟数格式，如180分钟、60分钟。如果没有明确时长则为未知",\n'
                '  "project": "咨询主题（如重疾险/医疗险/年金险/未知）",\n'
                '  "preference": "用户倾向（如重疾险/医疗险/无）",\n'
                '  "technician_name": "指定顾问姓名（如果用户明确提到顾问名字，如张伟、李小美等，否则为未知）",\n'
                '  "confirmation": "如果用户在回应确认问题，提取用户的回复内容（如是/好/可以/不/不要/改成后天等），否则为未知",\n'
                '  "booking_related": "布尔值（true/false，不加引号）。这句话是否与预约有关。信息不全也算 true，详见上方规则",\n'
                '  "info_complete": "布尔值（true/false，不加引号）。必需槽位是否齐全：指定了顾问名时需 start_time+project+duration；未指定时还需 gender。与 booking_related 相互独立",\n'
                '  "missing_info": "如果info_complete为false，请列出缺少的关键信息，如[start_time, project]等"\n'
                "}}\n"
                "再次强调：只输出纯JSON，不要有任何代码块标记或其他文字。"
            )
        )
    
    def parse_stream(self, user_input: str, chat_history: InMemoryChatMessageHistory,
                     memory_context: str = "") -> Generator[str, None, str]:
        """流式解析用户输入"""
        # 添加用户消息到历史
        chat_history.add_message(HumanMessage(content=user_input))
        
        # 构建历史字符串
        history_str = "\n".join(
            [f"用户：{m.content}" if m.type == "human" else f"客服：{m.content}" 
             for m in chat_history.messages]
        )
        
        # 流式调用LLM
        response_stream = self.chain.stream({
            "history": history_str,
            "user_input": user_input,
            "memory_context": memory_context or "",
        })
        ai_content = ""
        
        for chunk in response_stream:
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            ai_content += token
            yield token
        
        # 添加AI回复到历史
        chat_history.add_message(AIMessage(content=ai_content))
        return ai_content
    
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
                "missing_info": ["所有信息"],
            }

        return self._normalize(parsed)

    def _normalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """统一字段名并归一布尔值（兼容新旧字段名）"""
        out = dict(data)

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

        # 槽位值兜底为"未知"，避免 None 走到字符串比较
        for key in ("gender", "start_time", "duration", "project",
                    "preference", "technician_name", "confirmation"):
            val = out.get(key)
            if val is None or (isinstance(val, str) and not val.strip()):
                out[key] = "未知"
        return out
