"""
咨询域只读工具集（供有界 ReAct 循环的原生 function calling 使用）

三个工具全部**只读**（不写库、不下单、不改状态），契约沿用项目 D19 工具规范：
- name 动宾唯一
- description 写清「干什么 / 何时用 / 何时不用」
- args_schema 显式（Pydantic，extra="forbid"）
- 返回结构化 JSON：{status: ok|fallback|not_found, ...}，失败明确标 fallback，绝不编造

工具清单：
  knowledge_search   包装 KnowledgeRetriever（Prism MCP → 本地 FAISS → 关键词三级降级）
  advisor_profile    查顾问资料（technicians 表：姓名/性别/专长）
  advisor_schedule   查顾问已排档期（schedules 表：busy 时段）

注意：knowledge_search 不暴露 Prism 的 mode/rewrite_query/use_raptor/use_reasoning 给模型，
这些重型开关仍由 runtime_config（前端设置）注入，模型只决定「查什么、查几条」。
"""

import json
import asyncio
from typing import Type, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from langchain_core.tools import BaseTool


# ============================ 参数 schema ============================

class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="检索 query，例如「重疾险 保障范围」「理赔需要什么材料」")
    top_k: int = Field(default=3, ge=1, le=5, description="返回结果条数上限（1~5，默认 3）")


class AdvisorProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="", description="顾问姓名（如「张伟」）；留空表示列出全部顾问")


class AdvisorScheduleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="顾问姓名（必填，如「张伟」）")
    days: int = Field(default=7, ge=1, le=14, description="查询未来多少天的已排档期（1~14，默认 7）")


def _payload(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _truncate(text: str, limit: int = 500) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


# ============================ 工具实现 ============================

class KnowledgeSearchTool(BaseTool):
    """knowledge_search — 检索保险知识库（只读）"""

    name: str = "knowledge_search"
    description: str = (
        "检索保险知识库，获取产品条款/保障范围/理赔流程/网点地址等知识。"
        "当用户问保险产品、条款、理赔、公司信息等知识性问题时调用；"
        "只问顾问专长或档期时不要调用。"
    )
    args_schema: Type[BaseModel] = KnowledgeSearchInput

    def __init__(self, knowledge_retriever=None, **kwargs):
        super().__init__(**kwargs)
        self._retriever = knowledge_retriever

    def _ensure_retriever(self):
        if self._retriever is None:
            from .knowledge_retriever import KnowledgeRetriever
            self._retriever = KnowledgeRetriever()
        return self._retriever

    async def _arun(self, query: str, top_k: int = 3) -> str:
        try:
            docs = await self._ensure_retriever().search_knowledge(query, top_k=top_k)
        except Exception as e:
            return _payload({"status": "fallback", "reason": str(e), "query": query})

        docs = docs or []
        if not docs:
            return _payload({"status": "fallback", "reason": "no_result",
                             "query": query, "count": 0, "results": []})

        retriever = self._ensure_retriever()
        results = []
        for d in docs[:top_k]:
            results.append({
                "title": d.get("title", ""),
                "content": _truncate(d.get("content", "")),
                "score": float(d.get("score", 0) or 0),
            })
        return _payload({
            "status": "ok",
            "query": query,
            "count": len(results),
            "source": getattr(retriever, "last_source", "none"),
            "results": results,
        })

    def _run(self, *args, **kwargs) -> str:
        raise NotImplementedError("KnowledgeSearchTool 只支持异步调用 _arun")


class AdvisorProfileTool(BaseTool):
    """advisor_profile — 查顾问资料（只读）"""

    name: str = "advisor_profile"
    description: str = (
        "查询顾问资料（姓名/性别/擅长领域）。"
        "当用户问某位顾问擅长什么、有哪些顾问时调用；"
        "问顾问档期/有没有空时不要调用本工具，改用 advisor_schedule。"
    )
    args_schema: Type[BaseModel] = AdvisorProfileInput

    def __init__(self, appointment_service=None, technician_finder=None, **kwargs):
        super().__init__(**kwargs)
        self._service = appointment_service
        self._finder = technician_finder

    def _ensure_service(self):
        if self._service is None:
            from services.appointment_service import AppointmentService
            self._service = AppointmentService()
        return self._service

    def _ensure_finder(self):
        if self._finder is None:
            from agents.appointment.technician_finder import TechnicianFinder
            self._finder = TechnicianFinder()
        return self._finder

    @staticmethod
    def _line(t: dict) -> str:
        return f"- {t.get('name', '')}（{t.get('gender', '')}）：{t.get('strength', '')}"

    async def _arun(self, name: str = "") -> str:
        try:
            all_techs = await asyncio.to_thread(self._ensure_service().get_all_technicians)
            all_techs = all_techs or []
        except Exception as e:
            return _payload({"status": "fallback", "reason": str(e)})

        if not name or not str(name).strip():
            if not all_techs:
                return _payload({"status": "fallback", "reason": "no_technician_data"})
            lines = [self._line(t) for t in all_techs[:10]]
            return _payload({
                "status": "ok",
                "name": "",
                "count": len(all_techs),
                "technicians": [{"name": t.get("name", ""), "gender": t.get("gender", ""),
                                 "strength": t.get("strength", "")} for t in all_techs[:10]],
                "content": "系统内顾问资料：\n" + "\n".join(lines),
            })

        try:
            resolved = await asyncio.to_thread(self._ensure_finder().resolve_name, name)
        except Exception as e:
            return _payload({"status": "fallback", "reason": str(e)})

        matched = resolved.get("matched")
        if not matched:
            return _payload({
                "status": "not_found",
                "name": name,
                "candidates": resolved.get("candidates") or [],
            })

        target = next((t for t in all_techs if t.get("name") == matched), None)
        if target is None:
            return _payload({"status": "not_found", "name": name, "candidates": []})
        return _payload({
            "status": "ok",
            "name": matched,
            "count": 1,
            "technicians": [{"name": target.get("name", ""),
                             "gender": target.get("gender", ""),
                             "strength": target.get("strength", "")}],
            "content": self._line(target),
        })

    def _run(self, *args, **kwargs) -> str:
        raise NotImplementedError("AdvisorProfileTool 只支持异步调用 _arun")


class AdvisorScheduleTool(BaseTool):
    """advisor_schedule — 查顾问已排档期（只读）"""

    name: str = "advisor_schedule"
    description: str = (
        "查询某位顾问未来若干天的已排（busy）档期。"
        "当用户问某位顾问什么时候有空/这周有没有档期时调用；"
        "只问顾问擅长什么时不要调用本工具，改用 advisor_profile。"
    )
    args_schema: Type[BaseModel] = AdvisorScheduleInput

    def __init__(self, appointment_service=None, technician_finder=None, **kwargs):
        super().__init__(**kwargs)
        self._service = appointment_service
        self._finder = technician_finder

    def _ensure_service(self):
        if self._service is None:
            from services.appointment_service import AppointmentService
            self._service = AppointmentService()
        return self._service

    def _ensure_finder(self):
        if self._finder is None:
            from agents.appointment.technician_finder import TechnicianFinder
            self._finder = TechnicianFinder()
        return self._finder

    async def _arun(self, name: str, days: int = 7) -> str:
        try:
            resolved = await asyncio.to_thread(self._ensure_finder().resolve_name, name)
        except Exception as e:
            return _payload({"status": "fallback", "reason": str(e)})

        matched = resolved.get("matched")
        if not matched:
            return _payload({
                "status": "not_found",
                "name": name,
                "candidates": resolved.get("candidates") or [],
            })

        try:
            service = self._ensure_service()
            tech = await asyncio.to_thread(service.get_technician_by_name, matched)
            if not tech:
                return _payload({"status": "not_found", "name": matched, "candidates": []})
            tech_id = tech.get("id")

            from datetime import datetime, timedelta
            today = datetime.now().date()
            busy: List[dict] = []

            def _collect():
                out = []
                for i in range(int(days)):
                    day = today + timedelta(days=i)
                    schedules = service.get_technician_schedules(tech_id, day) or []
                    for s in schedules:
                        if s.get("status") != "busy":
                            continue
                        st, et = s.get("start_time"), s.get("end_time")
                        out.append({
                            "start": st.strftime("%Y-%m-%d %H:%M") if hasattr(st, "strftime") else str(st),
                            "end": et.strftime("%Y-%m-%d %H:%M") if hasattr(et, "strftime") else str(et),
                        })
                return out

            busy = await asyncio.to_thread(_collect)
        except Exception as e:
            return _payload({"status": "fallback", "reason": str(e), "name": matched})

        if busy:
            slots_text = "、".join(f"{b['start']}–{b['end'][11:]}" for b in busy[:5])
            content = f"{matched}未来{days}天已排档期：{slots_text}"
        else:
            content = f"{matched}未来{days}天暂无已排档期（可预约，具体以提交为准）"

        return _payload({
            "status": "ok",
            "name": matched,
            "days": days,
            "count": len(busy),
            "busy_slots": busy[:10],
            "content": content,
        })

    def _run(self, *args, **kwargs) -> str:
        raise NotImplementedError("AdvisorScheduleTool 只支持异步调用 _arun")


def build_consultation_tools(knowledge_retriever=None) -> List[BaseTool]:
    """构造咨询 ReAct 的三个只读工具（入口，便于测试替换依赖）"""
    return [
        KnowledgeSearchTool(knowledge_retriever=knowledge_retriever),
        AdvisorProfileTool(),
        AdvisorScheduleTool(),
    ]
