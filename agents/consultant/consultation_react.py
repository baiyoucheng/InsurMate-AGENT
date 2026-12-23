"""
咨询域 有界 ReAct 工具循环（原生 function calling + ToolMessage 回灌）

与预约确认节点的区别：
- 确认节点：单次 bind_tools 请求 → 程序直接消费 tool_calls 结果拼文案（不回灌，不循环）
- 咨询 ReAct：执行工具后把 AIMessage(tool_calls) + ToolMessage(observation) 回灌给模型，
  模型据此决定是否继续调用工具，直到不再发 tool_calls 或达到 max_steps

有界与只读：
- max_steps 默认 3（env CONSULTATION_REACT_MAX_STEPS）
- 单轮最多 3 个工具调用（超出部分回错误 observation，保证每个 tool_call_id 都有响应）
- 工具白名单 = 注册表；未知工具 / Pydantic 校验失败 / 重复调用：丢弃或跳过，不执行
- 单工具超时/异常 → 结构化 fallback observation，不向用户抛错
- 三个工具全部只读（不写库、不下单）
"""

import os
import json
import asyncio
from typing import Any, Dict, List, Optional, AsyncGenerator

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from .consultation_tools import build_consultation_tools


_PLANNER_SYSTEM_PROMPT = (
    "你是保险咨询机器人的检索规划器。根据用户问题，选择并调用下面的只读工具收集事实依据。"
    "你的工具调用结果会由系统执行并以 tool 消息返回给你，你可以据此决定是否继续调用工具。\n\n"
    "可用工具：\n"
    "1. knowledge_search：检索保险知识库（产品条款、保障范围、理赔流程、所需材料、网点地址、保费说明等）。"
    "用户问保险产品/条款/理赔/公司信息时调用；只问顾问专长或档期时不要调用。\n"
    "2. advisor_profile：查顾问资料（姓名、性别、擅长领域）。"
    "用户问某位顾问擅长什么、有哪些顾问时调用。\n"
    "3. advisor_schedule：查某位顾问未来若干天的已排（busy）档期。"
    "用户问某位顾问这周/明天有没有空、档期、排班时调用。\n\n"
    "规则：\n"
    "- 先判断这句话需要哪几个数据源，可以一次返回多个 tool_calls 并行取证。\n"
    "- knowledge_search 每次规划最多调用 1 次（系统有预算上限；需要更多候选可把 top_k 调到 5），"
    "不要重复调用。\n"
    "- 拿到足够信息后直接结束（不要再发起 tool_calls），不要重复调用参数相同的工具。\n"
    "- 不要编造工具结果；工具失败/超时会返回 status=fallback。\n"
    "- 你只负责取证，最终回答由另一个模块基于你收集到的证据生成。"
)


class ConsultationReAct:
    """咨询域有界 ReAct 规划循环（只产出证据 + 思考轨迹）"""

    DEFAULT_MAX_STEPS = 3
    MAX_CALLS_PER_ROUND = 3
    # 单工具超时（秒）：Prism 单次检索 20-45s，知识检索给足余量；本地 DB 工具 20s
    DEFAULT_TOOL_TIMEOUTS = {
        "knowledge_search": 120.0,
        "advisor_profile": 20.0,
        "advisor_schedule": 20.0,
    }
    # 单次规划的每工具执行预算：knowledge_search 会触发 Prism 检索（单次 20-45s），
    # 默认只放 1 次，避免模型多轮拆分查询把延迟放大 3 倍（需要更多候选用 top_k）
    DEFAULT_TOOL_BUDGETS = {
        "knowledge_search": 1,
    }

    def __init__(self, llm, knowledge_retriever=None, tools=None, max_steps=None):
        self.llm = llm
        self.knowledge_retriever = knowledge_retriever
        self.tools = tools if tools is not None else build_consultation_tools(
            knowledge_retriever=knowledge_retriever
        )
        self._registry = {t.name: t for t in self.tools}
        if max_steps is None:
            try:
                max_steps = int(os.getenv("CONSULTATION_REACT_MAX_STEPS", str(self.DEFAULT_MAX_STEPS)))
            except (TypeError, ValueError):
                max_steps = self.DEFAULT_MAX_STEPS
        self.max_steps = max(1, int(max_steps))
        # 最近一次 plan_stream 的结果（async generator 不能返回值，用属性回传）
        self.last_plan: Optional[Dict[str, Any]] = None

    # ---------------- 提示词 ----------------

    @staticmethod
    def _human_text(user_input: str, memory_context: str = "") -> str:
        return (
            f"用户问题：{user_input}\n\n"
            f"历史对话与用户记忆（可能为空）：{memory_context or '（无）'}"
        )

    # ---------------- 主循环 ----------------

    async def plan_stream(self, user_input: str,
                          memory_context: str = "") -> AsyncGenerator[str, None]:
        """
        有界 ReAct 规划循环。

        Yields:
            str: [THOUGHT][咨询机器人] 思考/工具轨迹 token
        Side effect:
            结果写入 self.last_plan（async generator 不能 return 值）：
            {"docs": 证据文档列表（与基线 _retrieve 同形）,
             "called_tools": 实际执行过的工具名列表,
             "tool_call_count": 累计 tool_calls 数,
             "steps": planner 调用次数,
             "failed": 规划是否异常中断}
        """
        docs: List[Dict[str, Any]] = []
        called_tools: List[str] = []
        seen_calls = set()
        executed_counts: Dict[str, int] = {}
        tool_call_count = 0
        steps = 0

        messages: List[Any] = [
            SystemMessage(content=_PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=self._human_text(user_input, memory_context)),
        ]

        try:
            # 只绑定一次（同一套只读工具，多轮规划复用 bound runnable）
            bound = self.llm.bind_tools(self.tools, tool_choice="auto")

            for step in range(self.max_steps):
                steps = step + 1
                ai = await bound.ainvoke(messages)
                messages.append(ai)
                tool_calls = getattr(ai, "tool_calls", None) or []
                if not tool_calls:
                    break

                # 本轮先完成校验 / 白名单 / 去重 / 预算判定（拒绝的立刻生成 observation），
                # 合法调用再并行执行（同一轮多个 tool_calls 用 asyncio.gather）
                round_msgs: Dict[int, ToolMessage] = {}
                accepted = []  # (idx, call_id, name, tool, call_args)
                for idx, call in enumerate(tool_calls):
                    name = str(call.get("name") or "").strip() if isinstance(call, dict) else ""
                    args = call.get("args") if isinstance(call, dict) else {}
                    args = dict(args) if isinstance(args, dict) else {}
                    call_id = call.get("id") or f"call_{step}_{idx}"
                    tool_call_count += 1

                    # ① 单轮调用数上限（超出仍回 observation，保证协议完整）
                    if idx >= self.MAX_CALLS_PER_ROUND:
                        round_msgs[idx] = ToolMessage(
                            content=json.dumps({"status": "error", "reason": "too_many_calls"},
                                               ensure_ascii=False),
                            tool_call_id=call_id, name=name or "unknown",
                        )
                        yield f"[THOUGHT][咨询机器人] ReAct 丢弃超额工具调用：{name}\n"
                        continue

                    # ② 白名单：只能调注册表里的只读工具
                    tool = self._registry.get(name)
                    if tool is None:
                        round_msgs[idx] = ToolMessage(
                            content=json.dumps({"status": "error", "reason": "unknown_tool",
                                                "name": name}, ensure_ascii=False),
                            tool_call_id=call_id, name=name or "unknown",
                        )
                        yield f"[THOUGHT][咨询机器人] ReAct 丢弃未知工具：{name}\n"
                        continue

                    # ③ Pydantic 参数校验（extra=forbid：多余/越界/缺必填都拦住）
                    schema = getattr(tool, "args_schema", None)
                    try:
                        validated = schema.model_validate(args) if schema is not None else None
                    except Exception as e:
                        round_msgs[idx] = ToolMessage(
                            content=json.dumps({"status": "error", "reason": "invalid_args",
                                                "detail": str(e)[:200]}, ensure_ascii=False),
                            tool_call_id=call_id, name=name,
                        )
                        yield f"[THOUGHT][咨询机器人] ReAct 参数校验失败，已丢弃：{name}\n"
                        continue
                    call_args = validated.model_dump() if validated is not None else args

                    # ④ 重复调用去重（跨轮生效；重复的仍回 observation 但不执行）
                    key = (name, json.dumps(call_args, sort_keys=True, ensure_ascii=False))
                    if key in seen_calls:
                        round_msgs[idx] = ToolMessage(
                            content=json.dumps({"status": "skipped", "reason": "duplicate_call"},
                                               ensure_ascii=False),
                            tool_call_id=call_id, name=name,
                        )
                        yield f"[THOUGHT][咨询机器人] ReAct 跳过重复调用：{name}\n"
                        continue
                    seen_calls.add(key)

                    # ⑤ 每工具执行预算（knowledge_search 默认 1 次，防 Prism 延迟放大）
                    budget = self._tool_budget(name)
                    if budget is not None and executed_counts.get(name, 0) >= budget:
                        round_msgs[idx] = ToolMessage(
                            content=json.dumps({"status": "skipped", "reason": "budget_exceeded",
                                                "budget": budget}, ensure_ascii=False),
                            tool_call_id=call_id, name=name,
                        )
                        yield f"[THOUGHT][咨询机器人] ReAct 跳过超额调用：{name}\n"
                        continue

                    executed_counts[name] = executed_counts.get(name, 0) + 1
                    accepted.append((idx, call_id, name, tool, call_args))
                    # 先发 THOUGHT 再执行：Prism 长耗时先 flush 一个 token，避免静默断连
                    yield f"[THOUGHT][咨询机器人] ReAct 调用工具：{self._brief(name, call_args)}\n"

                if accepted:
                    results = await asyncio.gather(*[
                        self._execute(tool, call_args)
                        for (_idx, _cid, _name, tool, call_args) in accepted
                    ])
                    for (idx, call_id, name, tool, call_args), (raw, payload) in zip(accepted, results):
                        called_tools.append(name)
                        round_msgs[idx] = ToolMessage(content=raw, tool_call_id=call_id, name=name)
                        # ⑥ 证据收集（同一 payload 格式，供最终生成复用基线 prompt）
                        self._collect_evidence(name, payload, docs)

                for idx in sorted(round_msgs):
                    messages.append(round_msgs[idx])

        except Exception as e:
            print(f"⚠️ [咨询ReAct] 规划失败，回退基线检索: {type(e).__name__}: {e}")
            self.last_plan = {
                "docs": self._dedupe(docs),
                "called_tools": called_tools,
                "tool_call_count": tool_call_count,
                "steps": steps,
                "failed": True,
            }
            return

        self.last_plan = {
            "docs": self._dedupe(docs),
            "called_tools": called_tools,
            "tool_call_count": tool_call_count,
            "steps": steps,
            "failed": False,
        }

    # ---------------- 工具执行 / 证据收集 ----------------

    def _tool_timeout(self, name: str) -> float:
        env_key = f"CONSULTATION_REACT_TIMEOUT_{name.upper()}"
        try:
            return float(os.getenv(env_key, self.DEFAULT_TOOL_TIMEOUTS.get(name, 30.0)))
        except (TypeError, ValueError):
            return self.DEFAULT_TOOL_TIMEOUTS.get(name, 30.0)

    def _tool_budget(self, name: str) -> Optional[int]:
        """单次规划内每工具执行预算（None=不限制）；env 可覆盖"""
        env_key = f"CONSULTATION_REACT_BUDGET_{name.upper()}"
        raw = os.getenv(env_key)
        if raw is not None:
            try:
                val = int(raw)
                return None if val < 0 else val
            except (TypeError, ValueError):
                pass
        return self.DEFAULT_TOOL_BUDGETS.get(name)

    async def _execute(self, tool, call_args: Dict[str, Any]):
        """执行工具：超时/异常都收敛成结构化 fallback，不抛出"""
        timeout = self._tool_timeout(tool.name)
        try:
            raw = await asyncio.wait_for(tool._arun(**call_args), timeout=timeout)
        except asyncio.TimeoutError:
            raw = json.dumps({"status": "fallback", "reason": "timeout"}, ensure_ascii=False)
        except Exception as e:
            raw = json.dumps({"status": "fallback", "reason": str(e)[:300]}, ensure_ascii=False)

        payload: Dict[str, Any] = {}
        if isinstance(raw, dict):
            payload = raw
            raw = json.dumps(raw, ensure_ascii=False)
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                payload = parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                payload = {}
        else:
            raw = json.dumps({"status": "fallback", "reason": "non_text_result"},
                             ensure_ascii=False)
        return raw, payload

    @staticmethod
    def _collect_evidence(name: str, payload: Dict[str, Any], docs: List[Dict[str, Any]]) -> None:
        """把工具结果转成与基线 _retrieve 同形的 doc dict（content/title/score/category/source）"""
        if not payload:
            return
        status = payload.get("status")

        if name == "knowledge_search":
            if status != "ok":
                return
            for r in payload.get("results") or []:
                docs.append({
                    "content": r.get("content", ""),
                    "title": r.get("title", ""),
                    "score": r.get("score", 0),
                    "category": "prism",
                    "source": payload.get("source") or "knowledge",
                })
            return

        if name == "advisor_profile":
            if status == "ok":
                content = payload.get("content") or ""
                if content:
                    docs.append({
                        "content": content,
                        "title": "顾问资料",
                        "score": 1.0,
                        "category": "顾问资料",
                        "source": "technicians_table",
                    })
            elif status == "not_found":
                candidates = payload.get("candidates") or []
                hint = (f"（候选：{'、'.join(candidates)}）" if candidates else "（无候选）")
                docs.append({
                    "content": f"未找到名为「{payload.get('name', '')}」的顾问{hint}",
                    "title": "顾问资料",
                    "score": 0.8,
                    "category": "顾问资料",
                    "source": "technicians_table",
                })
            return

        if name == "advisor_schedule":
            if status == "ok":
                content = payload.get("content") or ""
                if content:
                    docs.append({
                        "content": content,
                        "title": "顾问档期",
                        "score": 1.0,
                        "category": "顾问档期",
                        "source": "schedules_table",
                    })
            elif status == "not_found":
                candidates = payload.get("candidates") or []
                hint = (f"（候选：{'、'.join(candidates)}）" if candidates else "（无候选）")
                docs.append({
                    "content": f"未找到名为「{payload.get('name', '')}」的顾问{hint}",
                    "title": "顾问档期",
                    "score": 0.8,
                    "category": "顾问档期",
                    "source": "schedules_table",
                })
            return

    @staticmethod
    def _dedupe(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """按 content 去重，保留首次出现顺序"""
        seen, out = set(), []
        for d in docs:
            content = (d.get("content") or "").strip()
            if not content or content in seen:
                continue
            seen.add(content)
            out.append(d)
        return out

    @staticmethod
    def _brief(name: str, args: Dict[str, Any]) -> str:
        if name == "knowledge_search":
            return f"knowledge_search(query={args.get('query', '')!r}, top_k={args.get('top_k', 3)})"
        if name == "advisor_profile":
            return f"advisor_profile(name={args.get('name', '')!r})"
        if name == "advisor_schedule":
            return f"advisor_schedule(name={args.get('name', '')!r}, days={args.get('days', 7)})"
        return f"{name}({args})"
