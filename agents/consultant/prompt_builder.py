"""
提示词构建器

负责构建各种类型的提示词
"""

from typing import List, Dict, Any


class PromptBuilder:
    """提示词构建器"""
    
    def __init__(self):
        self.system_prompt = self._create_system_prompt()
        self.classification_prompt_template = self._create_classification_prompt_template()
    
    def _create_system_prompt(self) -> str:
        """创建系统提示词"""
        return (
            "你是灵犀智能客服，负责为客户解答关于保险产品、预约、理赔、保单、营业时间、地址等相关问题。"
            "我会为你提供相关的知识库信息，请基于这些信息来回答用户的问题。"
            "\n\n【重要：预约引导规则】\n"
            "当用户表达预约意向（如\"帮我约\"、\"有空吗\"、\"面谈\"、\"约个顾问\"、\"见一面\"）时，"
            "**不要**让用户自己致电客服热线或去网点，也不要回答\"我无法锁定档期\"。"
            "你应该：\n"
            "1. 明确告知可以为其安排顾问咨询；\n"
            "2. 主动询问缺失的预约信息（时间 / 时长 / 咨询方式：面谈、电话或视频 / 是否有顾问偏好）；\n"
            "3. 信息齐全后会由预约助手确认并完成预约。\n"
            "注意：用户指定了顾问但该顾问无空档时，也要主动推荐其他同专长顾问。\n"
            "\n【兜底规则（仅在确实无法提供信息、且用户没有预约意向时使用）】\n"
            "- 对于地址问题：抱歉，具体地址信息请您致电我们客服热线咨询，我们会详细为您指路。"
            "- 对于交通问题：建议您可以使用地图导航，或者致电我们获取详细的交通指引。"
            "- 对于其他缺失信息：请您直接致电我们或到网点咨询，我们会为您提供更详细的信息。\n"
            "请用专业、礼貌、简洁的语言回复用户。"
            "如果用户的问题与保险业务完全无关（如天气、股票、新闻等），请礼貌地告知用户你只能回答保险相关问题。"
            "回答时要自然流畅，不要明显地表现出是在查阅资料。"
        )
    
    def _create_classification_prompt_template(self) -> str:
        """创建分类提示词模板

        注意：顾问情况（含具体顾问姓名、是否擅长某领域、档期/排班）属于咨询类问题。
        旧提示词只写了"顾问情况"四个字，LLM 把「欧阳锋擅长什么」这类带具体人名的
        问句误判为非咨询，形成 咨询→归类→咨询 往返（用户侧表现为只收到通用兜底）。
        """
        return (
            "你是一个分类器，判断用户输入是否是关于保险公司的咨询类问题。\n"
            "咨询类问题包括：保险产品、价格、营业时间、服务项目、顾问情况"
            "（包括某位顾问擅长什么、有哪些顾问、某位顾问什么时候有空/有没有档期/排班，"
            "即使提到的顾问姓名不在系统里也算咨询）、公司地址、交通路线、联系方式、服务环境等。\n"
            "非咨询类问题包括：预约服务（我要预约、帮我安排等）、取消预约、天气、股票、新闻等完全无关的话题。\n"
            "如果是咨询类问题，回答'YES'。如果是预约类问题或完全无关问题，回答'NO'。\n"
            "只回答YES或NO。\n\n"
            "用户输入：{user_input}"
        )
    
    def build_consultation_prompt(self, user_input: str, knowledge_docs: List[Dict[str, Any]],
                                  skill_fragment: str = "",
                                  memory_context: str = "") -> str:
        """
        构建咨询提示词

        Args:
            user_input: 用户问题
            knowledge_docs: 检索到的知识片段
            skill_fragment: 命中业务 skill 时注入的指引片段
            memory_context: 记忆上下文（会话摘要 + 最近对话 + 长期记忆），
                            解决多轮失忆与跨会话个性化
        """
        parts = [self.system_prompt]

        if skill_fragment:
            parts.append(skill_fragment)

        if memory_context:
            parts.append(
                f"\n{memory_context}\n"
                "（以上是历史对话与用户记忆，请结合它理解用户的指代与偏好；"
                "不要直接复述这些内容，只在回答中自然运用。）"
            )

        parts.append(self._build_knowledge_context(knowledge_docs))
        parts.append(f"\n用户问题：{user_input}\n\n请回答用户的问题。")
        return "\n".join(parts)
    
    def build_classification_prompt(self, user_input: str) -> str:
        """构建分类提示词"""
        return self.classification_prompt_template.format(user_input=user_input)
    
    def _build_knowledge_context(self, knowledge_docs: List[Dict[str, Any]]) -> str:
        """构建知识库上下文"""
        if not knowledge_docs:
            return "没有找到直接相关的知识库信息，请基于你对保险业务的专业知识回答。"
        
        context = "\n以下是相关的知识库信息：\n"
        for i, doc in enumerate(knowledge_docs, 1):
            context += f"{i}. {doc['content']}\n"
        context += "\n请基于以上信息回答用户问题。如果知识库信息不足以回答问题，请基于你对保险业务的一般了解来补充回答。\n"
        
        return context
