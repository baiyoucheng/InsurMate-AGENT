from enum import Enum
busy_periods_dict = {}  # { technician_id: [ {"start": "...", "end": "..."} ] }

class StateEnum(Enum):
    CLASSIFY = "classify"
    APPOINTMENT = "appointment"
    CONSULT = "consult"
    OTHER = "other"
    
class SharedState:
    def __init__(self):
        self.value = StateEnum.CLASSIFY


class ConfirmationIntent(Enum):
    """
    确认推荐顾问等待节点下的五种用户意图（LLM 只允许输出这五个值之一）。

    - confirm_weather      → 纯确认（可夹带咨询）：调 get_current_weather，天气摆出来后落库
    - query_prism          → 取消/不约了/超时没回复：调 prism_search，产品信息兜底
    - update_slots         → 直接给新槽位：不调外部工具，走已实现槽位更新逻辑
    - continue_ask         → 预约相关但继续询问：不调外部工具，走已实现追问逻辑
    - task_classification  → 预约无关问题：不调外部工具，转回任务分类 Agent

    注意 `invalid` 不是第六种意图：它是框架侧对非枚举值的兜底。
    """
    CONFIRM_WEATHER = "confirm_weather"
    QUERY_PRISM = "query_prism"
    UPDATE_SLOTS = "update_slots"
    CONTINUE_ASK = "continue_ask"
    TASK_CLASSIFICATION = "task_classification"


INTENT_VALUES = {item.value for item in ConfirmationIntent}

# intent → 期望的外部工具（None 表示这类 intent 不调任何外部工具）
# 防御性丢弃依据：模型 tool_calls 里任何不属于期望工具的外部调用全部丢弃、记日志、不执行。
INTENT_TO_TOOL = {
    ConfirmationIntent.CONFIRM_WEATHER.value: "get_current_weather",
    ConfirmationIntent.QUERY_PRISM.value: "prism_search",
    ConfirmationIntent.UPDATE_SLOTS.value: None,
    ConfirmationIntent.CONTINUE_ASK.value: None,
    ConfirmationIntent.TASK_CLASSIFICATION.value: None,
}
