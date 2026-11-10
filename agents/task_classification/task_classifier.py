"""
任务分类器 - 专门负责判断用户请求的类型

职责：
1. 接收用户输入，分析其意图
2. 根据预定义的分类规则，将任务归类为：
   - appointment（预约任务）
   - query（查询任务）  
   - pay（支付任务）
   - statistics（统计任务）
   - other（其他任务）
3. 提供清晰的分类结果和置信度
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from typing import Dict, Any

from config.intent_lexicon import (
    BOOKING_FRAGMENTS,
    KNOWLEDGE_KEYWORDS,
    has_booking_action,
    has_booking_intent,
    has_knowledge_intent,
    has_product_question,
    has_question_shape,
    needs_multi_source,
)



class TaskClassifier:
    """任务分类器 - 使用LLM进行智能任务分类"""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self._initialize_prompt()
        self.chain = self.prompt | self.llm
    
    def _initialize_prompt(self):
        """初始化分类提示词模板"""
        self.prompt = PromptTemplate(
            input_variables=["task", "context"],
            template=(
                "你是一个服务预约系统的助手，你会处理来自用户和顾问的消息，你的任务是对本次任务进行分类。\n"
                "用户可能会咨询服务价格、有哪些保险顾问、各自的专业领域等，这类任务归类为查询任务。\n"
                "用户可能会请求预约，比如请帮我预约今天下午3点的服务1小时，这类任务归类为预约任务。\n"
                "appointment机器人也可能发来任务，告知用户选择了某位顾问做某个咨询，这类任务归类为支付任务。\n"
                "顾问可能会发来任务，比如告知某个用户需要延长服务时间，这类任务归类为预约任务。\n"
                "顾问也可能告知已完成当前任务，这类任务归类为统计任务。\n"
                "如果用户在同一句话里既问了知识问题（保障/条款/理赔/材料等），又表达了预约意向（帮我约/有空吗/面谈等），归类为复合任务。\n"
                "如果输入的任务与上述都无关，请归类为其它任务。\n"
                "请将以下任务归类为以下类别，输出只能选择以下之一：\n"
                "1. appointment（预约任务）\n"
                "2. query（查询任务）\n"
                "3. pay（支付任务）\n"
                "4. statistics（统计任务）\n"
                "5. composite（复合任务：同时要求解答知识与预约）\n"
                "6. other（其它任务）\n"
                "只返回类别英文名。\n\n"
                "举例说明：\n"
                "- 假如task为我要预约保险顾问1小时的保险咨询，则输出appointment。\n"
                "- 假如输入为我想问一下保险公司在哪里，则输出query。\n"
                "- 假如输入为重疾险保什么？顺便帮我约个顾问，则输出composite。\n"
                "- 假如输入为帮我约个懂理赔的顾问，顺便告诉我要带什么材料，则输出composite。\n"
                "- 注意：我想预约重疾险咨询只是预约（险种是服务项目），不算复合任务。\n\n"
                "对话上下文（可能为空）：\n{context}\n\n"
                "以下是本次归类任务:\n"
                "任务内容：{task}"
            )
        )
    
    # 真跨域判定关键词 —— 统一取自 config/intent_lexicon.py（单一来源，禁止本地另写一份）
    # 历史 bug：本地私有 _BOOKING_KW 缺「约一个」，而下游 KnowledgeWorkerSubAgent 有，
    # 导致「年金险有哪些？约一个相关顾问」在上游规则层弃权，跨域编排从未触发。

    def _rule_prejudge(self, task: str):
        """
        规则预判（LLM 之前的硬规则，降低误判、零成本）。

        **判据是"需要几个数据源"，不是"含不含某个词"。**
        每个源背后是一个 worker，源数 ≥2 就必须并行编排，单域 Agent 只能答一半：

          知识库(products) + 顾问资料(technicians)   「年金险有哪些？相关顾问有谁」
          知识库          + 顾问档期(schedules)      「重疾险保什么？张伟这周有空吗」
          顾问资料        + 顾问档期                 「张伟擅长什么？他有空吗」

        纯预约（「帮我预约孙立…重疾险」）源数为 0 —— 险种只是服务项目槽位，不是提问。
        """
        text = (task or "").strip()
        if not text:
            return None

        # 1) 多数据源 → 复合
        if needs_multi_source(text):
            return "composite"

        # 2) 产品问题 + 明确要求下单 → 复合（知识问答 + 预约意向）
        #    用 has_product_question：险种只是槽位时不算提问。
        #    用 has_booking_action："有空/档期"是问信息，不是下单。
        if not (has_product_question(text) and has_booking_action(text)):
            return None

        # 排除预约XX咨询这类单域：有预约+咨询但没有任何问句特征
        if "咨询" in text and "约" in text and not has_question_shape(text):
            return None

        return "composite"

    async def classify_task(self, task: str, context: str = "") -> str:
        """
        分类任务
        
        Args:
            task: 用户输入的任务内容
            
        Returns:
            str: 分类结果 ('appointment', 'query', 'pay', 'statistics', 'other')
        """
        # 规则预判优先（真跨域一眼可辨，省一次 LLM 调用）
        try:
            pre = self._rule_prejudge(task)
            if pre:
                print(f"【规则预判】{pre}")
                return pre
        except Exception:
            pass

        try:
            category_msg = await self.chain.ainvoke({"task": task, "context": context or ""})
            category = category_msg.content.strip().lower()
            
            # 验证分类结果是否有效
            valid_categories = {'appointment', 'query', 'pay', 'statistics', 'composite', 'other'}
            if category not in valid_categories:
                return 'other'  # 默认归类为其他
                
            return category
            
        except Exception as e:
            print(f"任务分类失败: {str(e)}")
            return 'other'  # 发生错误时默认归类为其他
    
    def get_category_description(self, category: str) -> str:
        """获取分类类别的描述信息"""
        descriptions = {
            'appointment': '预约任务 - 用户或顾问的预约相关请求',
            'query': '查询任务 - 用户咨询服务信息、价格、保险顾问等',
            'pay': '支付任务 - 完成预约后的支付相关事务',
            'statistics': '统计任务 - 顾问上报工作完成状态',
            'composite': '复合任务 - 同时要求解答知识与预约',
            'other': '其他任务 - 与保险服务无关的请求'
        }
        return descriptions.get(category, '未知任务类型')
