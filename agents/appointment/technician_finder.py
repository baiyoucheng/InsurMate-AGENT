"""
顾问查找器

负责根据用户需求查找合适的顾问
"""

import difflib
from typing import Optional, Dict, Any, Callable, List
from datetime import datetime, timedelta
from services.text_embedding import find_best_match_indices


# 专长关键词 → 用于「用户只说职业没说名字」的兜底
# 例："帮我约一个寿险顾问" → 应命中张伟（擅长寿险规划）
_SPECIALTY_HINTS = {
    "寿险": ("寿险", "人寿"),
    "重疾": ("重疾",),
    "医疗": ("医疗", "健康险"),
    "年金": ("年金", "养老", "增额"),
    "教育": ("教育金", "少儿"),
    "少儿": ("少儿", "教育金"),
    "意外": ("意外",),
    "车险": ("车险", "财产险"),
    "理赔": ("理赔",),
    "企业": ("企业", "团体", "雇主"),
}


class TechnicianFinder:
    """顾问查找器"""
    
    def __init__(self):
        pass

    # ==================== 姓名解析 ====================

    def resolve_name(self, name) -> Dict[str, Any]:
        """
        把用户说的名字解析成真实顾问（防止「孙立」这类假名字直接下单）。

        解析顺序：精确 → 去后缀 → 近似（difflib）→ 同姓 → 专长关键词。
        返回 {"matched": str|None, "candidates": [str], "reason": str}。
        matched 为 None 时 candidates 供用户确认，绝不瞎猜直接下单。
        """
        from services.appointment_service import AppointmentService

        cleaned = (name or "").strip()
        # 去掉常见后缀/语气词
        for suffix in ("顾问", "老师", "先生", "女士", "同学"):
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
        if not cleaned or cleaned in ("未知", "无", "随便", "都行"):
            return {"matched": None, "candidates": [], "reason": "empty"}

        all_techs = AppointmentService().get_all_technicians() or []
        names: List[str] = [t["name"] for t in all_techs]
        if not names:
            return {"matched": None, "candidates": [], "reason": "no_roster"}

        # 1) 精确
        if cleaned in names:
            return {"matched": cleaned, "candidates": [], "reason": "exact"}

        # 2) 同姓同长度（中文人名最常见的手误：孙立 / 孙丽）
        #    两字名的 difflib 相似度只有 0.5，会被默认阈值挡掉，必须单独判
        if len(cleaned) >= 2:
            same_surname_same_len = [
                n for n in names
                if n[0] == cleaned[0] and len(n) == len(cleaned)
            ]
            if len(same_surname_same_len) == 1:
                return {"matched": same_surname_same_len[0],
                        "candidates": same_surname_same_len, "reason": "surname_same_len"}
            if same_surname_same_len:
                return {"matched": None, "candidates": same_surname_same_len,
                        "reason": "surname_multi"}

        # 3) 近似（difflib，兜其它形近情形）
        close = difflib.get_close_matches(cleaned, names, n=3, cutoff=0.5)
        if close:
            return {"matched": close[0], "candidates": close, "reason": "fuzzy"}

        # 4) 单字姓匹配（"李顾问" → 李娜）
        if len(cleaned) == 1:
            same_surname = [n for n in names if n.startswith(cleaned)]
            if len(same_surname) == 1:
                return {"matched": same_surname[0], "candidates": same_surname,
                        "reason": "surname"}
            if same_surname:
                return {"matched": None, "candidates": same_surname, "reason": "surname_multi"}

        # 5) 专长关键词（"寿险顾问" → 擅长寿险的那位）
        for hint, kws in _SPECIALTY_HINTS.items():
            if hint in cleaned:
                hits = [
                    t["name"] for t in all_techs
                    if any(kw in (t.get("strength") or "") for kw in kws)
                ]
                if len(hits) == 1:
                    return {"matched": hits[0], "candidates": hits, "reason": "specialty"}
                if hits:
                    return {"matched": None, "candidates": hits, "reason": "specialty_multi"}

        # 6) 完全对不上：给出全部名字供确认（最多 5 个）
        return {"matched": None, "candidates": names[:5], "reason": "not_found"}

    def format_name_hint(self, name: str, resolved: Dict[str, Any]) -> str:
        """把解析结果转成给用户看的一句话"""
        from services.appointment_service import AppointmentService

        candidates = resolved.get("candidates") or []
        if not candidates:
            return f"\n抱歉，没有找到名为「{name}」的顾问。我可以为您推荐其他顾问，您也可以直接告诉我偏好的险种或时间。\n"

        # 候选带专长，方便用户挑
        all_techs = {t["name"]: t for t in (AppointmentService().get_all_technicians() or [])}
        parts = []
        for n in candidates[:3]:
            strength = (all_techs.get(n, {}).get("strength") or "")[:18]
            parts.append(f"{n}（{strength}）" if strength else n)
        joined = "、".join(parts)
        return (f"\n抱歉，没有找到名为「{name}」的顾问。"
                f"您是指 {joined} 吗？请回复正确的顾问姓名，或者告诉我您想咨询的险种，我来帮您推荐。\n")

    def parse_time_and_duration(self, start_time_str: str, duration_str: str) -> tuple:
        """解析预约时间和时长"""
        if not start_time_str or start_time_str == "未知":
            return None, None, None

        if not duration_str or duration_str == "未知":
            return None, None, None

        try:
            from config.time_config import time_config
            start_time = time_config.parse_datetime(start_time_str)
            if start_time is None:
                return None, None, None
            
            # 从字符串中提取数字作为时长（分钟）
            duration_min = int(''.join(filter(str.isdigit, str(duration_str))))
            if duration_min <= 0:
                return None, None, None

            end_time = start_time + timedelta(minutes=duration_min)
            return start_time, end_time, duration_min
        except Exception:
            return None, None, None
    
    def find_specific_technician(self, technician_name: str, start_time: datetime, 
                               end_time: datetime, yield_func: Optional[Callable] = None) -> Optional[Dict]:
        """查找指定顾问的可用性"""
        # 通过Services层访问数据库
        from services.appointment_service import AppointmentService
        appointment_service = AppointmentService()
        
        if yield_func:
            yield_func(f"[THOUGHT][预约机器人] 用户指定了顾问：{technician_name}，正在查询该顾问信息...\n")
        
        specific_tech = appointment_service.get_technician_by_name(technician_name)
        if specific_tech:
            if yield_func:
                yield_func(f"[THOUGHT][预约机器人] 找到顾问：{specific_tech['name']}，正在检查档期...\n")
            
            if appointment_service.is_technician_available(specific_tech["id"], start_time, end_time):
                if yield_func:
                    yield_func(f"[THOUGHT][预约机器人] {technician_name}顾问在指定时间有空\n")
                return specific_tech
            else:
                if yield_func:
                    yield_func(f"[THOUGHT][预约机器人] {technician_name}顾问在指定时间不空闲\n")
                return None
        else:
            if yield_func:
                yield_func(f"[THOUGHT][预约机器人] 未找到名为'{technician_name}'的顾问\n")
            return None

    def find_similar_available_technician(self, target_technician: Dict[str, Any], 
                                        start_time: datetime, end_time: datetime, 
                                        yield_func: Optional[Callable] = None) -> Optional[Dict]:
        """根据目标顾问的专长查找相似且可用的顾问"""
        # 通过Services层访问数据库
        from services.appointment_service import AppointmentService
        appointment_service = AppointmentService()
        
        if yield_func:
            yield_func(f"[THOUGHT][预约机器人] 正在根据{target_technician['name']}的专长查找相似顾问...\n")
        
        # 获取所有顾问
        all_techs = appointment_service.get_all_technicians()
        if not all_techs:
            return None
            
        # 排除目标顾问本身
        other_techs = [tech for tech in all_techs if tech['id'] != target_technician['id']]
        if not other_techs:
            return None
        
        # 获取目标顾问的专长
        target_strength = target_technician.get('strength', '')
        if not target_strength:
            return None
            
        # 使用文本嵌入找到最相似的顾问
        strengths = [tech.get('strength', '') for tech in other_techs]
        indices = find_best_match_indices(target_strength, strengths)
        
        if yield_func:
            yield_func(f"[THOUGHT][预约机器人] 根据专长相似度排序，准备检查可用性...\n")
        
        # 按相似度顺序检查顾问可用性
        for index in indices:
            similar_tech = other_techs[index]
            if appointment_service.is_technician_available(similar_tech["id"], start_time, end_time):
                if yield_func:
                    yield_func(f"[THOUGHT][预约机器人] 找到相似且可用的顾问：{similar_tech['name']}\n")
                return similar_tech
        
        if yield_func:
            yield_func(f"[THOUGHT][预约机器人] 没有找到相似且可用的顾问\n")
        return None
    
    def filter_technicians_by_preference(self, all_techs: list, preference: str) -> list:
        """根据偏好筛选顾问"""
        if not preference or preference == "无":
            return all_techs
        
        strengths = [tech.get("strength", "") for tech in all_techs]
        indices = find_best_match_indices(preference, strengths)
        return [all_techs[i] for i in indices]
    
    def find_available_technician(self, filtered_techs: list, all_techs: list, 
                                start_time: datetime, end_time: datetime, 
                                preference: str, gender: str = None, yield_func: Optional[Callable] = None) -> Optional[Dict]:
        """在顾问列表中查找可用顾问"""
        # 通过Services层访问数据库
        from services.appointment_service import AppointmentService
        appointment_service = AppointmentService()
        
        if yield_func:
            yield_func("[THOUGHT][预约机器人] 正在查找空闲顾问...\n")
        
        # 先在筛选后的顾问中查找
        for tech in filtered_techs:
            if appointment_service.is_technician_available(tech["id"], start_time, end_time):
                if yield_func:
                    yield_func(f"[THOUGHT][预约机器人] 找到空闲顾问：{tech['name']}\n")
                return tech
        
        # 如果有偏好但没找到，再在所有顾问中查找
        if preference and preference != "无" and filtered_techs != all_techs:
            if yield_func:
                yield_func("[THOUGHT][预约机器人] 偏好顾问无空闲，尝试查找所有顾问...\n")
            for tech in all_techs:
                if appointment_service.is_technician_available(tech["id"], start_time, end_time):
                    if yield_func:
                        yield_func(f"[THOUGHT][预约机器人] 找到空闲顾问：{tech['name']}\n")
                    return tech
        
        if yield_func:
            yield_func("[THOUGHT][预约机器人] 没有找到空闲顾问\n")
        return None
    
    def find_technician_with_thought(self, appointment_history: Dict[str, Any],
                                   yield_func: Optional[Callable] = None) -> Optional[Dict]:
        """
        带思考提示的顾问检索流程。

        返回统一结构，status 三态可区分（旧实现「不存在」和「没空」都返回 None，
        调用方只能靠二次查询去猜，导致假名字连替代推荐都不会给）：
          status="available" → technician 就位
          status="busy"      → 顾问存在但没空，带 recommended_technician 供确认
          status="not_found" → 顾问不存在，带 candidates 供用户确认
        时间/时长缺失时返回 None（与旧行为一致）。
        """
        # 通过Services层访问数据库
        from services.appointment_service import AppointmentService
        appointment_service = AppointmentService()
        
        preference = appointment_history.get("preference")
        gender = appointment_history.get("gender")
        start_time_str = appointment_history.get("start_time")
        duration_str = appointment_history.get("duration")
        technician_name = appointment_history.get("technician_name")
        
        # 解析时间和时长
        start_time, end_time, duration_min = self.parse_time_and_duration(start_time_str, duration_str)
        if not start_time or not end_time:
            if yield_func:
                yield_func("[THOUGHT][预约机器人] 预约时间或时长信息不完整，无法检索顾问\n")
            return None

        if yield_func:
            yield_func("[THOUGHT][预约机器人] 正在解析预约时间和时长...\n")

        # 优先处理指定顾问
        if technician_name and technician_name != "未知":
            resolved = self.resolve_name(technician_name)
            # 名字对不上：直接返回 not_found + 候选，不进入相似推荐（没有专长可比）
            if not resolved["matched"]:
                if yield_func:
                    yield_func(
                        f"[THOUGHT][预约机器人] 未找到名为'{technician_name}'的顾问，"
                        f"候选：{resolved['candidates'][:3]}\n"
                    )
                return {
                    "status": "not_found",
                    "technician": None,
                    "candidates": resolved["candidates"],
                    "original_name": technician_name,
                }

            real_name = resolved["matched"]
            target_tech = appointment_service.get_technician_by_name(real_name)
            if not target_tech:
                return {"status": "not_found", "technician": None,
                        "candidates": resolved["candidates"], "original_name": technician_name}

            if yield_func:
                yield_func(f"[THOUGHT][预约机器人] 用户指定了顾问：{real_name}，正在查询该顾问信息...\n")

            if appointment_service.is_technician_available(target_tech["id"], start_time, end_time):
                if yield_func:
                    yield_func(f"[THOUGHT][预约机器人] {real_name}顾问在指定时间有空\n")
                return {"status": "available", "technician": target_tech}

            # 存在但没空 → 找相似
            if yield_func:
                yield_func(f"[THOUGHT][预约机器人] {real_name}顾问在指定时间不空闲\n")
            similar_tech = self.find_similar_available_technician(
                target_tech, start_time, end_time, yield_func
            )
            if similar_tech:
                return {
                    "status": "busy",
                    "technician": None,
                    "original_technician": target_tech,
                    "recommended_technician": similar_tech,
                    "requires_confirmation": True,
                }
            return {"status": "busy", "technician": None,
                    "original_technician": target_tech,
                    "recommended_technician": None, "requires_confirmation": False}

        # 通用查询逻辑
        if yield_func:
            yield_func("[THOUGHT][预约机器人] 正在检索所有顾问数据...\n")
        
        all_techs = appointment_service.get_all_technicians()
        if not all_techs:
            if yield_func:
                yield_func("[THOUGHT][预约机器人] 没有找到任何顾问数据\n")
            return None

        # 再根据偏好筛选顾问
        filtered_techs = self.filter_technicians_by_preference(all_techs, preference)
        if yield_func and preference and preference != "无":
            yield_func(f"[THOUGHT][预约机器人] 根据偏好'{preference}'进一步筛选，找到{len(filtered_techs)}位顾问\n")
        
        # 查找可用顾问
        picked = self.find_available_technician(
            filtered_techs, all_techs, start_time, end_time, preference, gender, yield_func
        )
        if picked:
            return {"status": "available", "technician": picked}
        return None
