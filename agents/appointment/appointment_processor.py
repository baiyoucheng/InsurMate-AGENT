"""
预约处理器

负责协调整个预约流程
"""

import os
import json
import asyncio
import aiohttp
from typing import Dict, Any, AsyncGenerator, Optional, List, Type
from pydantic import BaseModel, ConfigDict, Field
from .input_parser import InputParser
from .technician_finder import TechnicianFinder
from .message_builder import MessageBuilder
from .appointment_database import AppointmentDatabase
from .tool_registry import ToolRegistry, PrismSearchTool
from config.constants import INTENT_TO_TOOL
from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate


# 天气查询城市：海保人寿总部在海口，客户也以海口网点为主，
# 所以天气提示默认查海口而不是北京（可用 WEATHER_CITY 覆盖）。
# 注意：config/time_config.py 里的"北京时间"指时区 UTC+8，与天气城市无关，不要改。
WEATHER_CITY_API = os.getenv("WEATHER_CITY", "Haikou")      # OpenWeather 用英文名
WEATHER_CITY_CN = os.getenv("WEATHER_CITY_CN", "海口")       # 给用户看的城市名


class WeatherInput(BaseModel):
    """get_current_weather 的参数 schema：city 必填、无默认值（防模型瞎编城市）"""
    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="查询天气的城市（英文名，如 Haikou）；业务默认值海口由系统侧注入，不在此设默认")


class WeatherMCPTool(BaseTool):
    """Weather API 工具

    契约（面试可讲）：
    - name 动宾唯一：get_current_weather
    - description 写清「干什么 / 何时用 / 何时不用」
    - args_schema 显式：city **必填**、无默认值（海口默认值由业务侧注入，防模型瞎编城市）
    - 返回结构化 JSON {status: ok|fallback, ...}：失败明确标 fallback，**绝不编造天气数据**
    """
    name: str = "get_current_weather"
    description: str = (
        "获取指定城市的当前天气。仅在需要给用户出行/预约天气提示时调用；"
        "用户只是确认预约、改期、询问槽位时不要调用。"
    )
    args_schema: Type[BaseModel] = WeatherInput

    def __init__(self):
        super().__init__()
        # 将 API key 和 URL 定义为类属性而不是实例属性
        self._api_key = os.getenv("OPENWEATHER_API_KEY")
        self._base_url = "https://api.openweathermap.org/data/2.5/weather"

    async def _get_weather_data(self, city: str = None) -> str:
        """异步获取天气数据（默认海口由调用方注入；city=None 时兜底海口）"""
        city = city or WEATHER_CITY_API
        city_cn = WEATHER_CITY_CN if city == WEATHER_CITY_API else city
        if not self._api_key:
            # 无 key：明确标记 fallback，不编造"晴朗"
            return json.dumps({"status": "fallback", "reason": "no_api_key", "city": city_cn}, ensure_ascii=False)

        try:
            params = {
                "q": city,
                "appid": self._api_key,
                "units": "metric",
                "lang": "zh_cn"
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(self._base_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()

                        # 提取天气信息
                        temp = data["main"]["temp"]
                        feels_like = data["main"]["feels_like"]
                        description = data["weather"][0]["description"]
                        humidity = data["main"]["humidity"]
                        wind_speed = data.get("wind", {}).get("speed", 0)

                        return json.dumps({
                            "status": "ok",
                            "city": city_cn,
                            "temp": temp,
                            "feels_like": feels_like,
                            "description": description,
                            "humidity": humidity,
                            "wind_speed": wind_speed,
                        }, ensure_ascii=False)
                    else:
                        return json.dumps({"status": "fallback", "reason": f"http_{response.status}",
                                           "city": city_cn}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"status": "fallback", "reason": str(e), "city": city_cn}, ensure_ascii=False)

    def _run(self, city: str = None) -> str:
        """同步版本 - 不推荐使用"""
        return json.dumps({"status": "fallback", "reason": "sync_not_supported"}, ensure_ascii=False)

    async def _arun(self, city: str = None) -> str:
        """异步版本"""
        return await self._get_weather_data(city)


class AppointmentProcessor:
    """预约处理器"""
    
    def __init__(self, input_parser: InputParser, technician_finder: TechnicianFinder,
                 message_builder: MessageBuilder, appointment_database: AppointmentDatabase, llm=None):
        self.input_parser = input_parser
        self.technician_finder = technician_finder
        self.message_builder = message_builder
        self.appointment_database = appointment_database
        self.llm = llm
        
        # 初始化天气工具和 agent（LangChain 1.0 create_agent，基于 LangGraph）
        if self.llm:
            self.weather_tool = WeatherMCPTool()
            self.tools = [self.weather_tool]
            
            # LangChain 1.0：create_agent 取代 create_openai_tools_agent + AgentExecutor
            self.weather_agent = create_agent(
                model=self.llm,
                tools=self.tools,
                system_prompt=(
                    f"你是一个智能助手，可以获取天气信息并生成个性化的预约成功提示。"
                    f"查询天气时必须调用工具，城市固定为{WEATHER_CITY_CN}（海保人寿总部所在地），"
                    f"不要臆造天气数据，也不要用其他城市代替。"
                ),
            )

        # Host 侧工具注册表：仅注册两个必须走 MCP 的外部能力。
        # 预约本地逻辑（槽位更新/追问/转分类/兜底）不注册——它们是已实现程序，不走传输层。
        self.tool_registry = ToolRegistry()
        self.tool_registry.register(self.weather_tool if self.llm else WeatherMCPTool())
        self.tool_registry.register(PrismSearchTool())
    
    def update_history_from_data(self, appointment_history: Dict[str, Any], data: Dict[str, Any]) -> bool:
        """从解析数据更新预约历史"""
        # 检查是否在等待用户确认推荐顾问
        if appointment_history.get('awaiting_confirmation'):
            # 但用户可能是**发起了一笔新预约**（而不是在回应推荐）。
            # 旧实现无条件把输入当推荐回应，于是"再约一次"这类请求被吞掉，
            # 表现为「缺少：（空列表）」+ 空回复。
            if self._looks_like_new_booking(data):
                appointment_history.pop('awaiting_confirmation', None)
                appointment_history.pop('recommended_technician', None)
                appointment_history.pop('original_technician', None)
                appointment_history.pop('confirmed_technician', None)
            else:
                return self._handle_recommendation_response(appointment_history, data)

        # 用户正在回答"没有找到某顾问，您是指X吗" → 优先处理改名
        if appointment_history.get('pending_name') and data.get('technician_name'):
            self._apply_technician_name(appointment_history, data["technician_name"])

        # 只更新有值的字段，避免覆盖之前的信息
        for key in ["duration", "gender", "start_time", "project"]:
            if data.get(key) and data[key] != "未知":
                appointment_history[key] = data[key]

        # 顾问名特殊处理：写入即校验，不存在的名字不进正式槽位
        # （旧实现直接赋值，导致「孙立」这类假名字一路走到确认块和下单）
        if data.get("technician_name") and data["technician_name"] != "未知":
            self._apply_technician_name(appointment_history, data["technician_name"])

        # preference特殊处理
        if data.get("preference") and data["preference"] != "未知":
            appointment_history["preference"] = data["preference"]

        # 名字还没解决（等用户确认正确姓名）→ 不算完成，也不追问其它槽位
        if appointment_history.get('pending_name'):
            return False

        # 检查是否收集齐所有必需信息
        # 必需信息：时间、项目、时长
        # 如果指定了顾问名，则不需要性别；否则性别也是必需的
        required_fields = ["start_time", "project", "duration"]
        technician_name = appointment_history.get("technician_name")
        
        if not technician_name or technician_name == "未知":
            # 没有指定顾问，需要性别来筛选
            required_fields.append("gender")
        
        has_all_required = all(
            appointment_history.get(field) and appointment_history[field] != "未知" 
            for field in required_fields
        )

        # 二次确认：信息齐全时先请用户确认，避免"一次说全就立即下单"导致改期时重复预约
        # （用户已明确确认过 confirmation 时直接放行）
        if has_all_required and not appointment_history.get("confirmed_by_user"):
            user_confirmed = str(data.get("confirmation", "") or "").strip().lower()
            positive = ['是', '好', '可以', '同意', '确定', 'yes', 'ok', '行', '对']
            negative = ['不', '不要', '不行', '不同意', '改', '换', 'no']
            if any(p in user_confirmed for p in negative):
                # 用户要求修改：不完成，继续追问新信息
                appointment_history["awaiting_confirm"] = True
                return False
            if any(p in user_confirmed for p in positive):
                appointment_history["confirmed_by_user"] = True
                appointment_history["awaiting_confirm"] = False
                return True
            # 未经确认 → 标记待确认，由 handle_incomplete_info 输出确认追问
            appointment_history["awaiting_confirm"] = True
            return False

        return has_all_required

    @staticmethod
    def _looks_like_new_booking(data: Dict[str, Any]) -> bool:
        """
        判断这一轮是不是"从头发起一笔新预约"，而不是在回应推荐顾问。

        关键：必须区分"本轮用户真的说了时间/项目"和"跨轮回填把旧值填进来"。
        `_backfill_slots_from_history` 会给缺失槽位补 project（可能还有时间），
        如果只看 data 里有没有 start_time/project，一句「是」也会被误判成新预约，
        于是 awaiting_confirmation 被清掉 → 又把同一条推荐重发一遍（实测踩过）。

        所以要求：有 time + project **且** 不是在等确认的短回复。
        """
        confirmation = str(data.get("confirmation") or "").strip()
        # 短确认回复（是/好/可以/不/换）一律视为"在回应推荐"，不是新预约
        if confirmation and confirmation not in ("未知",):
            if len(confirmation) <= 4 and any(
                k in confirmation for k in ("是", "好", "可以", "对", "行", "不", "换", "改", "yes", "ok", "no")
            ):
                return False

        start = data.get("start_time")
        project = data.get("project")
        has_time = start and start != "未知"
        has_project = project and project != "未知"
        return bool(has_time and has_project)

    def _apply_technician_name(self, appointment_history: Dict[str, Any], raw_name: str) -> None:
        """
        写入顾问名并校验。

        匹配到真实顾问 → 写规范化后的名字（孙立 → 孙丽）；
        匹配不到       → 不写槽位，记 pending_name，等用户确认候选。
        """
        try:
            resolved = self.technician_finder.resolve_name(raw_name)
        except Exception as e:
            print(f"⚠️ 顾问名解析失败: {e}")
            resolved = {"matched": None, "candidates": [], "reason": "error"}

        if resolved.get("matched"):
            appointment_history["technician_name"] = resolved["matched"]
            appointment_history.pop("pending_name", None)
            appointment_history.pop("pending_candidates", None)
            # 名字被近似匹配纠正过 → 记下来，界面上明确告知用户
            # （否则「孙立」被静默改成「孙丽」，用户根本不知道自己输错了，
            #   等于换了个顾问还不吭声——这是实测发现的产品问题）
            if resolved.get("reason") in ("fuzzy", "surname", "surname_same_len", "specialty") \
                    and resolved["matched"] != raw_name.strip():
                appointment_history["name_corrected_from"] = raw_name.strip()
            else:
                appointment_history.pop("name_corrected_from", None)
        else:
            appointment_history.pop("technician_name", None)
            appointment_history["pending_name"] = raw_name
            appointment_history["pending_candidates"] = resolved.get("candidates") or []

    def _handle_recommendation_response(self, appointment_history: Dict[str, Any], data: Dict[str, Any]) -> bool:
        """处理用户对推荐顾问的回应"""
        user_response = data.get('confirmation', '').lower()
        
        # 判断用户是否同意推荐
        positive_responses = ['是', '好', '可以', '同意', '确定', 'yes', 'ok', '行']
        negative_responses = ['不', '不要', '不行', '不同意', '换', 'no']
        
        is_positive = any(pos in user_response for pos in positive_responses)
        is_negative = any(neg in user_response for neg in negative_responses)
        
        if is_positive and not is_negative:
            # 用户同意推荐，更新顾问信息
            recommended_tech = appointment_history.get('recommended_technician')
            if recommended_tech:
                appointment_history['confirmed_technician'] = recommended_tech
                appointment_history['awaiting_confirmation'] = False
                return True  # 表示可以进行预约
        elif is_negative:
            # 用户拒绝推荐
            appointment_history['recommendation_declined'] = True
            appointment_history['awaiting_confirmation'] = False
            return True  # 表示需要处理拒绝情况
        
        # 用户回应不明确，继续等待
        # 这里返回 False，表示信息还不完整，需要继续等待用户输入
        return False

    # ==================== 确认节点意图到工具调用的执行 ====================

    async def execute_confirmation_tool(self, intent: str, tool_calls: List[Dict[str, Any]]) -> Optional[str]:
        """
        按 intent 期望工具，从本轮 tool_calls 里取出唯一合法的那一个执行；其余全部丢弃。

        tool_calls 为原生 function calling 的 AIMessage.tool_calls 形状：
        [{"name": ..., "args": {...}, "id": ..., "type": "tool_call"}]。

        防御性丢弃（面试重点）：LLM 可能在该 invalid 时多吐外部工具，如果盲目执行就真的调了。
        只执行「intent 对应的期望工具」，同批其它外部工具全部丢弃+记日志，不执行。
        前提：这两个外部工具都只读、幂等、无副作用（天气/检索满足）。
        """
        expected = INTENT_TO_TOOL.get(intent)
        if expected is None:
            self._drop_unexpected_tools(intent, tool_calls)
            return None

        selected = None
        for call in (tool_calls or []):
            name = str(call.get("name") or "").strip() if isinstance(call, dict) else ""
            if name == expected:
                if selected is None:
                    selected = call
                else:
                    print(f"⚠️ [工具防御] intent={intent} 出现多个 {expected}，只保留第一个")
            else:
                print(f"⚠️ [工具防御] intent={intent} 丢弃不期望的工具调用: {name}")
        if selected is None:
            print(f"⚠️ [工具防御] intent={intent} 期望工具 {expected} 未被调用（模型漏了），不阻塞")
            return None

        tool = self.tool_registry.get(expected)
        if tool is None:
            print(f"⚠️ [工具防御] 注册表找不到 {expected}，跳过")
            return None

        args = selected.get("args")
        args = dict(args) if isinstance(args, dict) else {}

        # Pydantic 参数校验（各工具自己的 args_schema）：
        # 必填/类型/范围（如 top_k 1-20、mode 枚举）与多余参数（extra="forbid"）都在这层拦住。
        # 校验失败 → 丢弃该调用、返回 None → 上层 fallback 接住（天气通用提醒 / prism 兜底检索）。
        schema = getattr(tool, "args_schema", None)
        if schema is not None:
            try:
                validated = schema.model_validate(args)
            except Exception as e:
                print(f"⚠️ [参数校验] intent={intent} 期望工具 {expected} 的参数不合法，已丢弃该调用: {e}")
                return None
            args = validated.model_dump()

        try:
            # 结构化工具对象执行：适配层把校验后的 args 传入，返回字符串
            raw = await tool._arun(**args)
        except Exception as e:
            print(f"⚠️ 工具 {expected} 执行失败（已跳过）: {e}")
            return None

        if isinstance(raw, str):
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                return raw
            return payload
        return raw

    def _drop_unexpected_tools(self, intent: str, tool_calls: List[Dict[str, Any]],
                               expected: Optional[str] = None) -> None:
        """非工具 intent（或超出期望工具）下模型多吐的外部工具全部丢弃、记日志（不执行）。

        expected 为 None 时按 INTENT_TO_TOOL 取；期望工具本身已被执行，只记录其余多余调用。
        """
        if expected is None:
            expected = INTENT_TO_TOOL.get(intent)
        for call in (tool_calls or []):
            name = str(call.get("name") or "") if isinstance(call, dict) else ""
            if name and name != expected:
                print(f"⚠️ [工具防御] intent={intent} 不应调外部工具，丢弃: {name}")

    async def make_weather_note(self, city: str = None,
                                tool_calls: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        生成天气温馨提示文本。

        - tool_calls：模型本轮的原生 AIMessage.tool_calls（name/args/id）。
          其中有 get_current_weather 调用 → 用模型给的 args 执行（city 缺省补海口）；
          模型漏调（该调没调）→ 框架按业务默认城市海口补一个调用，不阻塞。
        - 工具返回 ok → 拼「城市 天气描述，气温x°C…」
        - 工具返回 fallback / 未配置 key / 超时 → 只说「出行前请关注天气」，**绝不编造**
        """
        calls = [c for c in (tool_calls or []) if isinstance(c, dict)]
        has_weather_call = any(c.get("name") == "get_current_weather" for c in calls)
        if has_weather_call:
            # 原生 args 中 city 缺失/为空时用业务默认城市（海口）兜底
            for c in calls:
                if c.get("name") == "get_current_weather":
                    args = dict(c.get("args") or {})
                    if not str(args.get("city") or "").strip():
                        args["city"] = city or WEATHER_CITY_API
                    c["args"] = args
        else:
            calls = calls + [{
                "name": "get_current_weather",
                "args": {"city": city or WEATHER_CITY_API},
                "id": "framework_fallback",
                "type": "tool_call",
            }]
        try:
            result = await asyncio.wait_for(
                self.execute_confirmation_tool("confirm_weather", calls),
                timeout=20.0,
            )
        except asyncio.TimeoutError:
            print("⚠️ [天气] confirm 阶段天气查询超时（20s），使用通用提醒")
            return "出行前请关注天气变化，合理安排行程"
        except Exception as e:
            print(f"⚠️ [天气] confirm 阶段天气查询失败（已跳过）: {e}")
            return "出行前请关注天气变化，合理安排行程"

        if not isinstance(result, dict) or result.get("status") != "ok":
            return "出行前请关注天气变化，合理安排行程"
        city_cn = result.get("city") or WEATHER_CITY_CN
        desc = result.get("description") or "天气未知"
        temp = result.get("temp")
        feels = result.get("feels_like")
        humidity = result.get("humidity")
        wind = result.get("wind_speed")
        parts = [f"{city_cn}当前{desc}"]
        if temp is not None:
            parts.append(f"气温{temp}°C")
        if feels is not None:
            parts.append(f"体感{feels}°C")
        if humidity is not None:
            parts.append(f"湿度{humidity}%")
        if wind is not None:
            parts.append(f"风速{wind}m/s")
        return "，".join(parts)

    def build_product_fallback_reply(self, project: str = "") -> str:
        """query_prism 的产品信息兜底（预约没成，别让用户空手走）"""
        head = "您刚才想预约相关产品的顾问，预约虽然没成功，这里先给您大概的保险责任和产品信息："
        if project and project != "未知":
            return f"您刚才想预约「{project}」相关产品的顾问，这里先给您大概的保险责任和产品信息："
        return head

    async def _prism_search_fallback(self, query: str) -> Optional[Dict[str, Any]]:
        """
        query_prism 意图下模型**漏了** prism_search tool_call 时，框架直接调注册表里的 prism 工具兜底。

        这是「该调没调不崩」的落点：行为正确（检索照发），模型输出仍算错，由评估层记录。
        """
        tool = self.tool_registry.get("prism_search")
        if tool is None:
            return None
        try:
            raw = await asyncio.wait_for(
                tool._arun(query=query, top_k=5, mode="normal"), timeout=90.0
            )
        except Exception as e:
            print(f"⚠️ [prism] 兜底检索失败（已跳过）: {e}")
            return None
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None
        return raw
    
    async def handle_unclear_intent(self, user_input: str, appointment_history: Dict[str, Any],
                                    unrelated_callback=None, state=None) -> AsyncGenerator[str, None]:
        """
        处理"看起来不像在说预约"的输入 —— **不退回路由器**。

        背景（真实死循环故障）：
          路由器已判定 appointment 才把请求派给预约 Agent。预约 Agent 若把请求退回，
          路由器会再次判定 appointment 并派回来，形成 归类→预约→归类→预约 的循环，
          最后由 UnrelatedHandler 用固定道歉文案堵死用户。

        这里只做两件事：
          1. 手上有槽位（用户正在办一笔预约）→ 在本域追问缺失项，附带给一个"换话题"的出口；
          2. 手上没有任何槽位 → 才允许把请求交回路由器（唯一合法转交，且只发生一次）。
        """
        has_context = any(
            appointment_history.get(k) not in (None, "", "未知")
            for k in ("start_time", "duration", "project", "technician_name", "gender")
        )

        if has_context:
            # 正在办预约：追问而不是退回
            missing = self._missing_slots(appointment_history)
            if missing:
                question = self.message_builder.create_missing_info_questions(missing)
                yield "[THOUGHT][预约机器人]用户这句话不像在补充预约信息，但手上已有预约正在办理，先追问缺失项"
                yield (f"[REPLY][预约机器人]{question}"
                       "（如果您想咨询别的问题，也可以直接告诉我。）\n")
            else:
                # 槽位其实齐了却没有 finished —— 直接引导确认
                yield ("[REPLY][预约机器人]\n请问需要我按上面的信息为您下单吗？"
                       "回复\"是\"即可确认，或告诉我需要修改的内容。\n")
            return

        # 没有任何预约上下文：这才是唯一合法的转交场景
        yield "[THOUGHT][预约机器人]用户输入与预约无关，且手上没有进行中的预约，交回归类处理"
        if unrelated_callback:
            try:
                result = await unrelated_callback(user_input)
                if hasattr(result, "__aiter__"):
                    async for token in result:
                        yield token
                elif result:
                    yield result
            except Exception as e:
                yield f"[ERROR]处理请求时发生错误: {str(e)}\n"
                yield self.message_builder.create_unrelated_message()
        else:
            yield self.message_builder.create_unrelated_message()

    @staticmethod
    def _missing_slots(appointment_history: Dict[str, Any]) -> list:
        """按当前槽位算还缺哪几项（与 handle_incomplete_info 同一套规则）"""
        missing = []
        if not appointment_history.get("start_time") or appointment_history.get("start_time") == "未知":
            missing.append("start_time")
        if not appointment_history.get("project") or appointment_history.get("project") == "未知":
            missing.append("project")
        if not appointment_history.get("duration") or appointment_history.get("duration") == "未知":
            missing.append("duration")
        name = appointment_history.get("technician_name")
        if not name or name == "未知":
            if not appointment_history.get("gender") or appointment_history.get("gender") == "未知":
                missing.append("gender")
        return missing

    async def handle_unrelated_request(self, user_input: str, unrelated_callback, state) -> AsyncGenerator[str, None]:
        """处理与预约无关的请求"""
        # 注意：这里不重置状态，因为在调用处已经设置了状态
        # 保持预约历史不被清空
        
        if unrelated_callback:
            try:
                yield "[REPLY][预约机器人]和预约信息无关，已交给归类机器人处理\n"
                result = await unrelated_callback(user_input)
                if hasattr(result, '__aiter__'):
                    async for token in result:
                        yield token
                else:
                    yield result
            except Exception as e:
                yield f"[ERROR]处理请求时发生错误: {str(e)}\n"
                yield self.message_builder.create_unrelated_message()
        else:
            yield self.message_builder.create_unrelated_message()
    
    async def handle_complete_appointment(self, appointment_history: Dict[str, Any], 
                                        session_id: str) -> AsyncGenerator[str, None]:
        """处理预约信息完整的情况"""
        # 检查是否用户拒绝了推荐
        if appointment_history.get('recommendation_declined'):
            reply = self.message_builder.create_recommendation_declined_message(self.llm)
            yield f"[REPLY][预约机器人]{reply}"
            # 清理状态
            appointment_history.pop('recommendation_declined', None)
            appointment_history.pop('recommended_technician', None)
            appointment_history.pop('original_technician', None)
            return
        
        # 检查是否用户确认了推荐顾问
        if appointment_history.get('confirmed_technician'):
            tech = appointment_history['confirmed_technician']
            # 标记为推荐顾问用于成功消息显示
            tech['is_recommendation'] = True
            tech['original_technician'] = appointment_history.get('original_technician')
            # 旧实现调用了不存在的 _process_successful_appointment（全仓无此方法），
            # 导致「推荐替代顾问→用户说是」必抛 AttributeError
            async for token in self._process_successful_appointment_stream(
                tech, appointment_history, session_id
            ):
                yield token
            appointment_history.pop('confirmed_technician', None)
            appointment_history.pop('recommended_technician', None)
            appointment_history.pop('original_technician', None)
            yield "[SIGNAL]booking_succeeded"
            return
        
        # 检查是否在等待用户确认推荐顾问
        if appointment_history.get('awaiting_confirmation'):
            # 用户回应不明确，重新询问
            yield f"[REPLY][预约机器人]\n请您明确回复\"是\"或\"不\"，我好为您安排预约。\n"
            return

        # 收集思考过程
        thought_msgs = []
        def collect_thoughts(msg):
            thought_msgs.append(msg)
        
        result = self.technician_finder.find_technician_with_thought(appointment_history, collect_thoughts)
        
        # 输出所有思考过程
        for msg in thought_msgs:
            yield msg

        # 时间/时长缺失：无法检索，保留槽位等用户补
        if result is None:
            yield f"[REPLY][预约机器人]{self.message_builder.create_appointment_failure_message('未知')}"
            yield "[SIGNAL]booking_failed"
            return

        status = result.get("status")

        # 顾问不存在 → 给候选，不下单，槽位保留
        if status == "not_found":
            hint = self.technician_finder.format_name_hint(
                result.get("original_name", ""), result
            )
            yield f"[REPLY][预约机器人]{hint}"
            yield "[SIGNAL]booking_failed"
            return

        if status == "busy":
            if result.get("requires_confirmation"):
                original_tech = result.get('original_technician')
                recommended_tech = result.get('recommended_technician')

                recommendation_msg = self.message_builder.create_technician_recommendation_message(
                    original_tech, recommended_tech, appointment_history, self.llm
                )
                yield f"[REPLY][预约机器人]{recommendation_msg}"

                appointment_history['recommended_technician'] = recommended_tech
                appointment_history['original_technician'] = original_tech
                appointment_history['awaiting_confirmation'] = True

                yield "[SIGNAL]recommendation_pending"
                return

            # 顾问没空且无替代可推荐
            reply = self.message_builder.create_appointment_failure_message(
                appointment_history.get("technician_name")
            )
            yield f"[REPLY][预约机器人]{reply}"
            yield "[SIGNAL]booking_failed"
            return

        tech = result.get("technician") if status == "available" else None
        if tech:
            # 正常预约流程（流式：先发成功消息，再补天气提示）
            # 原因：天气 Agent 要调 LLM+外部 API，静默可达 25 秒，
            # 浏览器/代理会因长时间无数据而断连（前端显示"服务暂时不可用"）。
            async for token in self._process_successful_appointment_stream(
                tech, appointment_history, session_id
            ):
                yield token
            yield "[SIGNAL]booking_succeeded"
        else:
            reply = self.message_builder.create_appointment_failure_message(
                appointment_history.get("technician_name")
            )
            yield f"[REPLY][预约机器人]{reply}"
            yield "[SIGNAL]booking_failed"

    
    async def _process_successful_appointment_stream(
        self, tech: Dict[str, Any], appointment_history: Dict[str, Any], session_id: str
    ) -> AsyncGenerator[str, None]:
        """
        处理预约成功（流式）。

        顺序很关键：
        1. 保存预约 → 立即输出「预约成功 + 完整预约详情」（用户立刻看到结果，不会因等待断连）
        2. 再调天气 Agent（带超时）→ 作为附加温馨提示追加

        旧实现把天气生成放在返回之前，静默 25 秒导致浏览器断开，
        前端只能显示「服务暂时不可用」。
        """
        start_time, end_time, duration_min = self.technician_finder.parse_time_and_duration(
            appointment_history["start_time"],
            appointment_history["duration"],
        )
        success = self.appointment_database.save_appointment(
            tech["id"], start_time, end_time, appointment_history, session_id
        )
        if not success:
            yield f"[REPLY][预约机器人]{self.message_builder.create_save_failure_message()}"
            return

        # 更新内存中的忙碌时段
        self.appointment_database.update_memory_schedule(tech["id"], start_time, end_time)

        # 1) 立即输出成功消息（含时间/时长/方式/项目）
        base = self.message_builder.create_appointment_success_message(tech, appointment_history)
        yield f"[REPLY][预约机器人]{base}"

        # 2) 天气提示（可选，带超时；失败不影响预约结果）
        #    确认节点查过天气则直接复用（weather_note），不重复调外部工具
        note = appointment_history.get("weather_note")
        if note:
            yield f"\n\n🌤️ 温馨提示：\n{note}\n"
            appointment_history.pop("weather_note", None)
            return
        if not (self.llm and hasattr(self, 'weather_agent')):
            return

        yield "[THOUGHT][预约机器人] 正在获取天气信息生成出行提示...\n"
        prompt = (
            f"请获取{WEATHER_CITY_CN}今天的天气信息，然后结合天气为用户生成温馨的保险咨询预约提示。"
            f"顾问姓名：{tech['name']}。请根据天气给出出行建议，并提醒客户携带身份证件和已有保单。"
            f"不要编造天气，必须使用工具返回的真实数据。"
        )
        try:
            import asyncio
            result = await asyncio.wait_for(
                self.weather_agent.ainvoke(
                    {"messages": [{"role": "user", "content": prompt}]}
                ),
                timeout=20.0,
            )
            messages = result.get("messages", [])
            agent_output = ""
            if messages:
                last = messages[-1]
                agent_output = getattr(last, "content", "") or str(last)
            if agent_output:
                yield f"\n\n🌤️ 温馨提示：\n{agent_output}\n"
        except asyncio.TimeoutError:
            print("⚠️ 天气提示生成超时（20s），已跳过（预约本身已完成）")
        except Exception as e:
            print(f"⚠️ 天气提示生成失败（已跳过）: {e}")

    async def handle_incomplete_info(self, data: Dict[str, Any], appointment_history: Dict[str, Any]) -> AsyncGenerator[str, None]:
        """处理信息不完整的情况（含"信息齐全待用户确认"的二次确认提示）"""

        # 顾问名没解析出来 → 优先请用户确认姓名，不要一边问时间一边假装有顾问
        pending = appointment_history.get("pending_name")
        if pending:
            resolved = {
                "matched": None,
                "candidates": appointment_history.get("pending_candidates") or [],
            }
            hint = self.technician_finder.format_name_hint(pending, resolved)
            yield "[THOUGHT][预约机器人]用户指定的顾问名未匹配到顾问表，需要澄清"
            yield f"[REPLY][预约机器人]{hint}"
            return

        # 二次确认：信息齐全但用户尚未确认
        if appointment_history.get("awaiting_confirm"):
            parts = []
            for key, label in (("start_time", "时间"), ("duration", "时长"),
                               ("gender", "方式"), ("project", "项目"),
                               ("technician_name", "顾问")):
                val = appointment_history.get(key)
                if val and val != "未知":
                    parts.append(f"{label}：{val}")
            summary = "｜".join(parts) if parts else "（信息已收集完整）"
            yield "[THOUGHT][预约机器人]预约信息已收集完整，等待用户确认"
            corrected = appointment_history.get("name_corrected_from")
            note = ""
            if corrected:
                note = (f"\n（提示：您输入的「{corrected}」未匹配到顾问，"
                        f"已为您匹配到「{appointment_history.get('technician_name')}」。"
                        f"如需更换请直接告知。）")
            yield (f"[REPLY][预约机器人]\n请确认预约信息：{summary}{note}\n"
                   "回复\"是/可以\"确认预约，或告知需要修改的内容。\n")
            return

        # 确定缺失的信息
        missing = []
        technician_name = appointment_history.get("technician_name")
        
        # 基本必需信息
        if not appointment_history.get("start_time") or appointment_history.get("start_time") == "未知":
            missing.append("start_time")
        if not appointment_history.get("project") or appointment_history.get("project") == "未知":
            missing.append("project")
        if not appointment_history.get("duration") or appointment_history.get("duration") == "未知":
            missing.append("duration")
        
        # 如果没有指定顾问名，则需要性别
        if not technician_name or technician_name == "未知":
            if not appointment_history.get("gender") or appointment_history.get("gender") == "未知":
                missing.append("gender")

        # 槽位其实已经齐了，只是还没走确认（例如上一轮 awaiting_confirm 被清掉）：
        # 这种情况下不能再输出"缺少："（空列表），而应直接请用户确认。
        if not missing:
            parts = []
            for key, label in (("start_time", "时间"), ("duration", "时长"),
                               ("gender", "方式"), ("project", "项目"),
                               ("technician_name", "顾问")):
                val = appointment_history.get(key)
                if val and val != "未知":
                    parts.append(f"{label}：{val}")
            summary = "｜".join(parts) if parts else "（信息已收集完整）"
            yield "[THOUGHT][预约机器人]预约信息已齐全，请用户确认"
            yield (f"[REPLY][预约机器人]\n请确认预约信息：{summary}\n"
                   "回复\"是/可以\"确认预约，或告知需要修改的内容。\n")
            appointment_history["awaiting_confirm"] = True
            return

        reply = self.message_builder.create_missing_info_questions(missing)
        yield f"[THOUGHT][预约机器人]用户的预约信息不完整，缺少：{', '.join(missing)}，我需要询问用户补充这些信息"
        yield f"[REPLY][预约机器人]{reply}"
