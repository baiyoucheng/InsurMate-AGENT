"""
Web界面路由

处理前端页面渲染和聊天功能
"""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from api.chat_handler import ProcessUserInput_stream
import logging

# 创建logger实例
logger = logging.getLogger(__name__)
# 模板配置
templates = Jinja2Templates(directory="web/templates")

# Web路由器
router = APIRouter(tags=["Web界面"])

class ChatRequest(BaseModel):
    message: str
    state: str | None = None

@router.get("/", response_class=HTMLResponse, summary="主页")
async def read_root(request: Request):
    """渲染主页聊天界面"""
    return templates.TemplateResponse("index.html", {"request": request})

@router.post("/chat/stream", summary="流式聊天")
async def chat_stream_endpoint(chat: ChatRequest):
    """处理流式聊天请求"""
    async def token_generator():
        async for token in ProcessUserInput_stream(chat.message):
            yield token
    return StreamingResponse(token_generator(), media_type="text/plain")

@router.post("/chat", summary="兼容性聊天接口")
async def chat_endpoint(chat: ChatRequest):
    """兼容性聊天接口，建议使用/chat/stream"""
    async def token_generator():
        async for token in ProcessUserInput_stream(chat.message):
            yield token
    return StreamingResponse(token_generator(), media_type="text/plain")

@router.get("/eval", response_class=HTMLResponse, summary="评测看板页面")
async def eval_page(request: Request):
    """渲染评测看板（评估驱动开发）"""
    return templates.TemplateResponse("eval_dashboard.html", {"request": request})

@router.get("/memory", response_class=HTMLResponse, summary="记忆管理页面")
async def memory_page(request: Request):
    """渲染记忆管理（账本 / 长期记忆 / 注入预览）"""
    return templates.TemplateResponse("memory_management.html", {"request": request})

@router.post("/chat/reset", summary="重置会话状态")
async def chat_reset_endpoint(new_session: bool = False):
    """
    重置会话。

    - new_session=false（默认）：只重置状态机与槽位，保留账本（评估隔离用）
    - new_session=true：**开启新会话** —— 换 session_id。
      对应前端「清空对话」按钮：用户点它就是想重新开始，不该再被上一单的槽位
      和机器人自己说过的话影响。

      真实故障：点了「清空对话」后说"预约保险顾问"，直接弹出上一单残留的
      "时间 14:00｜30 分钟｜面谈｜重疾险｜张伟" —— 用户什么都没说就被要求确认。
      根因是按钮只清了前端 DOM，服务端槽位与账本原封不动。
    """
    import api.chat_handler as ch
    import uuid
    from api.chat_handler import task_agent
    try:
        task_agent.classification_processor.reset_conversation()
        appt_agent = getattr(task_agent, "appointment_agent", None)
        if appt_agent is not None and hasattr(appt_agent, "reset"):
            appt_agent.reset()

        if new_session:
            old_sid = ch.global_session_id
            ch.global_session_id = str(uuid.uuid4())
            # Agent 内部也持有 session_id，必须一起换，
            # 否则它们仍按旧会话读账本（账本里还有机器人自己说过的
            # "和预约信息无关"，会继续污染解析器）
            if appt_agent is not None:
                appt_agent.session_id = ch.global_session_id
                if hasattr(appt_agent, "chat_history"):
                    appt_agent.chat_history.clear()
            consult_agent = getattr(task_agent, "consultant_agent", None)
            if consult_agent is not None:
                consult_agent.session_id = ch.global_session_id
            return {
                "status": "ok",
                "new_session": True,
                "previous_session_id": old_sid,
                "session_id": ch.global_session_id,
            }

        return {"status": "ok", "new_session": False,
                "session_id": ch.global_session_id}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

@router.get("/user_behavior", response_class=HTMLResponse, summary="用户行为分析页面")
async def user_behavior_page(request: Request):
    """用户行为分析页面"""
    return templates.TemplateResponse("user_behavior_analysis.html", {"request": request})

@router.get("/knowledge", response_class=HTMLResponse, summary="知识库管理页面")
async def knowledge_page(request: Request):
    """知识库管理页面"""
    # 通过API层获取知识库数据
    try:
        from api.knowledge import get_all_knowledge
        
        # 调用API层函数获取数据
        knowledge_data = await get_all_knowledge()
        documents = knowledge_data.get("documents", [])
        categories = knowledge_data.get("categories", [])
        
        return templates.TemplateResponse("knowledge_management.html", {
            "request": request,
            "documents": documents,
            "categories": categories
        })
    except Exception as e:
        return templates.TemplateResponse("knowledge_management.html", {
            "request": request,
            "documents": [],
            "categories": [],
            "error": str(e)
        })

@router.get("/technician", response_class=HTMLResponse, summary="顾问状态页面")
async def technician_page(request: Request):
    """顾问状态页面"""
    # 通过API层获取顾问数据
    try:
        from api.technician import get_all_technicians
        
        # 调用API层函数获取数据
        technicians = await get_all_technicians()
        
        return templates.TemplateResponse("technician.html", {
            "request": request,
            "technicians": technicians
        })
    except Exception as e:
        return templates.TemplateResponse("technician.html", {
            "request": request,
            "technicians": [],
            "error": str(e)
        })

@router.get("/technician_schedule", response_class=HTMLResponse, summary="顾问排班页面")
async def technician_schedule_page(request: Request):
    """顾问排班页面"""
    try:
        from api.technician import get_all_technicians_schedule_today
        from config.time_config import time_config
        
        # 获取当前日期
        current_date = time_config.current_date_str()
        
        # 通过API层获取所有顾问的排班数据
        schedules_data = await get_all_technicians_schedule_today()
        
        # 构建排班数据格式 - 直接使用API返回的数据
        schedule = []
        for schedule_item in schedules_data:
            schedule.append({
                "id": schedule_item["technician_id"],
                "name": schedule_item["technician_name"],
                "busy_periods": schedule_item["busy_periods"]
            })
        
        return templates.TemplateResponse("technician_schedule.html", {
            "request": request,
            "schedule": schedule,
            "current_date": current_date
        })
    except Exception as e:
        logger.error(f"加载顾问排班数据失败: {str(e)}")
        return templates.TemplateResponse("technician_schedule.html", {
            "request": request,
            "schedule": [],
            "error": str(e)
        })

@router.get("/user_behavior_analysis", response_class=HTMLResponse, summary="用户行为分析页面")
async def user_behavior_analysis_page(request: Request):
    """用户行为分析页面"""
    return templates.TemplateResponse("user_behavior_analysis.html", {"request": request})

@router.get("/admin", summary="系统管理（重定向到评测看板）")
async def admin_dashboard():
    """
    旧的管理仪表板路由。

    原实现引用不存在的 admin_dashboard.html 模板，访问必 500；
    现重定向到已实现的评测看板（保留旧链接兼容）。
    """
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/eval", status_code=307)

@router.get("/admin/database", summary="数据库管理（重定向到记忆管理）")
async def database_admin_page():
    """
    旧的数据库管理路由（模板 database_admin.html 缺失，原实现必 500）。

    现重定向到记忆管理页（含对话账本 / 长期记忆，即数据管理视图）。
    """
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/memory", status_code=307)
