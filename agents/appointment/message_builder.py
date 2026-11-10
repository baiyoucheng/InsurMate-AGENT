"""
消息构建器

负责构建各种响应消息
"""

from typing import Dict, Any, List


class MessageBuilder:
    """消息构建器"""
    
    def __init__(self):
        self.missing_info_prompts = {
            "gender": "请问您希望以哪种方式进行咨询？面谈、电话还是视频？",
            "start_time": "请问您希望什么时间来咨询？",
            "duration": "请问您预计咨询大约需要多长时间？通常为30分钟或60分钟",
            "project": "请问您想咨询哪类保险？比如重疾险、医疗险、年金险等",
            "preference": "请问您有特定的保险需求或偏好吗？比如重疾险、医疗险、车险等"
        }
    
    def create_appointment_success_message(self, tech: Dict[str, Any],
                                          appointment_history: Dict[str, Any] = None) -> str:
        """创建预约成功消息（含时间/时长/方式，避免用户无法确认预约细节）"""
        detail = ""
        if appointment_history:
            parts = []
            start_time = appointment_history.get("start_time")
            duration = appointment_history.get("duration")
            gender = appointment_history.get("gender")
            project = appointment_history.get("project")
            if start_time and start_time != "未知":
                parts.append(f"时间：{start_time}")
            if duration and duration != "未知":
                parts.append(f"时长：{duration}")
            if gender and gender not in ("未知", "无"):
                parts.append(f"方式：{gender}")
            if project and project != "未知":
                parts.append(f"项目：{project}")
            if parts:
                detail = "\n预约详情：" + "｜".join(parts)

        # 检查是否是推荐顾问
        if tech.get('is_recommendation'):
            original_tech = tech.get('original_technician', {})
            return (f"\n已为您预约{tech['name']}顾问。预约成功！"
                    f"（原指定的{original_tech.get('name', '')}顾问时间冲突，{tech['name']}在相同领域同样专业）"
                    f"{detail}"
                    "温馨提示：咨询时请携带有效身份证件，如已有保单请一并带来，便于顾问为您提供更精准的方案。\n")
        else:
            return (f"\n已为您预约{tech['name']}顾问。预约成功！"
                    f"{detail}"
                    "温馨提示：咨询时请携带有效身份证件，如已有保单请一并带来，便于顾问为您提供更精准的方案。\n")

    def create_technician_recommendation_message(self, original_tech: Dict[str, Any], 
                                               recommended_tech: Dict[str, Any], 
                                               appointment_history: Dict[str, Any],
                                               llm=None) -> str:
        """创建顾问推荐消息，使用LLM生成个性化措辞"""
        project = appointment_history.get('project', '保险咨询服务')
        start_time = appointment_history.get('start_time', '')
        
        if llm:
            try:
                # 构建LLM提示
                prompt = f"""
                作为一个专业的保险预约助手，用户想预约{original_tech['name']}顾问做{project}咨询，但{original_tech['name']}顾问在{start_time}这个时间段不空闲。

                我找到了一位相似的顾问：
                - 姓名：{recommended_tech['name']}
                - 专长：{recommended_tech.get('strength', '')}

                原顾问专长：{original_tech.get('strength', '')}

                请帮我生成一段温馨、专业的推荐话术，告诉用户原顾问没空，但推荐顾问在相同领域同样专业，这个时间段有空，询问用户是否愿意预约推荐顾问。

                要求：
                1. 语气温和、专业
                2. 突出推荐顾问的专业性
                3. 明确询问用户意愿
                4. 字数控制在80字以内
                """
                
                response = llm.invoke(prompt)
                if hasattr(response, 'content'):
                    generated_msg = response.content.strip()
                    if generated_msg:
                        return f"\n{generated_msg}\n"
                
            except Exception as e:
                print(f"LLM生成推荐消息失败: {e}")
        
        # 如果LLM失败，使用默认消息
        return (f"\n抱歉，{original_tech['name']}顾问在{start_time}这个时间段不空闲。"
                f"不过{recommended_tech['name']}顾问在{project}方面同样专业，"
                f"这个时间段有空，请问您愿意让我帮您预约{recommended_tech['name']}顾问吗？\n")

    def create_recommendation_declined_message(self, llm=None) -> str:
        """创建用户拒绝推荐时的消息"""
        if llm:
            try:
                prompt = """
用户拒绝了我推荐的顾问，请帮我生成一段专业、温馨的回复，表达理解并提供其他选择建议。

要求：
1. 表达理解用户的选择
2. 提供其他解决方案（如换时间、重新选择等）
3. 保持专业和友好的语气
4. 字数控制在60字以内
"""
                response = llm.invoke(prompt)
                if hasattr(response, 'content'):
                    generated_msg = response.content.strip()
                    if generated_msg:
                        return f"\n{generated_msg}\n"
            except Exception as e:
                print(f"LLM生成拒绝消息失败: {e}")
        
        # 默认消息
        return "\n好的，我理解您的选择。您可以选择其他时间段，或者我可以为您重新推荐其他顾问。请问您还有其他需要吗？\n"
    
    def create_appointment_failure_message(self, technician_name: str) -> str:
        """创建预约失败消息"""
        if technician_name and technician_name != "未知":
            # 通过Services层访问数据库
            from services.appointment_service import AppointmentService
            appointment_service = AppointmentService()
            specific_tech = appointment_service.get_technician_by_name(technician_name)
            if specific_tech:
                return f"\n抱歉，{technician_name}顾问在您选择的时间段不空闲。请选择其他时间，或者我可以为您推荐其他顾问。\n"
            else:
                return f"\n抱歉，没有找到名为'{technician_name}'的顾问。请确认顾问姓名，或者我可以为您推荐其他顾问。\n"
        else:
            return "\n抱歉，该时间段没有合适的顾问空闲，请选择其他时间或调整偏好。\n"
    
    def create_missing_info_questions(self, missing_info: List[str]) -> str:
        """根据缺失信息创建询问"""
        questions = [self.missing_info_prompts.get(field, f"请补充{field}信息") for field in missing_info]
        return "\n" + " ".join(questions) + "\n"
    
    def create_unrelated_message(self) -> str:
        """创建无关请求的消息"""
        return "[REPLY][预约机器人]抱歉，我无法处理这个问题。我只能帮您处理保险服务相关的预约。请问您需要预约服务吗？\n"
    
    def create_parse_error_message(self) -> str:
        """创建解析错误消息"""
        return "[REPLY][预约机器人]\n解析失败，请重试。\n"
    
    def create_save_failure_message(self) -> str:
        """创建保存失败消息"""
        return "\n抱歉，预约保存失败，请重试。\n"
