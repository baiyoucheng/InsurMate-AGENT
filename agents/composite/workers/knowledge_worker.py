"""知识检索子 Agent —— 只读并行检索 Prism / 本地知识库"""

from typing import Any, Dict
from .base import WorkerSubAgent
from config.intent_lexicon import (
    BOOKING_FRAGMENTS,
    KNOWLEDGE_KEYWORDS,
    strip_booking_fragments,
)



class KnowledgeWorkerSubAgent(WorkerSubAgent):
    """
    知识检索子 Agent。

    唯一使用 LLM 的子 Agent（把检索到的片段压成要点摘要）；
    其余三个返回结构化数据，不产生额外 LLM 调用。
    """

    name = "knowledge"
    uses_llm = True

    def __init__(self, knowledge_retriever, llm=None):
        self.knowledge_retriever = knowledge_retriever
        self.llm = llm

    async def run(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        try:
            # 关键：复合任务的原句含预约意图（"顺便帮我约个顾问"），
            # 直接拿去检索会稀释语义、相关度极低（实测 0.001）。
            # 先用规则剥离预约片段，只保留知识问句部分再检索。
            knowledge_query = self._extract_knowledge_query(query)
            docs = await self.knowledge_retriever.search_knowledge(knowledge_query, top_k=5)
            docs = docs or []
            # 过滤低相关度噪声：上游 KnowledgeRetriever 已对 Prism 结果做阈值过滤，
            # 这里再兜一层（不保留 "or docs[:2]" 的兜底——宁可报 0 也不谎报命中）
            docs = [d for d in docs if float(d.get("score") or 0) >= 0.01]
            source = getattr(self.knowledge_retriever, "last_source", "none")
            summary = await self._summarize(knowledge_query, docs)
            return {
                "worker": self.name,
                "count": len(docs),
                "docs": [
                    {
                        "content": (d.get("content") or "")[:600],
                        "score": d.get("score", 0),
                        "title": d.get("title", ""),
                    }
                    for d in docs[:5]
                ],
                "source": source,
                "summary": summary,
                "knowledge_query": knowledge_query,
            }
        except Exception as e:
            return {"worker": self.name, "count": 0, "docs": [], "error": str(e)}

    # 预约意图片段统一取自 config/intent_lexicon.py（与上游 TaskClassifier 同源）
    def _extract_knowledge_query(self, query: str) -> str:
        """
        从复合句中提取知识问句部分（剥离预约意图片段）。

        例："重疾险保什么？顺便帮我约个顾问"
            → "重疾险保什么？"
        """
        text = (query or "").strip()
        if not text:
            return text

        # 优先：按句号/问号/逗号切分，取包含知识特征的分句
        import re
        sentences = [s.strip() for s in re.split(r"[。！？!?\n，,；;]", text) if s.strip()]
        matched = [s for s in sentences if any(k in s for k in KNOWLEDGE_KEYWORDS)]
        if matched:
            # 对命中的分句再剥离预约片段，避免"帮我约个懂理赔的顾问"这类残留噪音
            cleaned_parts = []
            for s in matched:
                s = strip_booking_fragments(s)
                s = s.strip(" 的个")
                if s:
                    cleaned_parts.append(s)
            result = " ".join(cleaned_parts).strip()
            return result or " ".join(matched)

        # 退路：剥离预约片段后的剩余文本
        return strip_booking_fragments(text) or text

    async def _summarize(self, query: str, docs: list) -> str:
        """把检索片段压成回答要点（无 LLM 时退化为首条片段）"""
        if not docs:
            return ""
        if self.llm is None:
            return (docs[0].get("content") or "")[:300]
        context = "\n\n".join((d.get("content") or "")[:500] for d in docs[:4])
        prompt = (
            "你是保险知识助手。请基于下面的知识片段，直接、简洁地回答用户问题（200字内）。\n"
            "要求：\n"
            "1. 只使用片段中的事实，不要编造\n"
            "2. 不要评论片段是否充分，直接给出能回答的部分\n"
            "3. **只回答产品/条款相关的那部分问题**。如果用户同时问了'有哪位顾问'、\n"
            "   '相关顾问有谁'这类涉及具体顾问名字的问题，**不要回答**——\n"
            "   顾问姓名由另一个并行模块基于顾问管理系统提供，你只说一句\n"
            "   '顾问人选见下方推荐'即可，不要写'知识库未列出顾问姓名'这类话\n"
            "4. 若用户问的是「有几位顾问/谁在值班/顾问专业背景」这类**顾问团队概况**，\n"
            "   而片段里只有「顾问均持有资格证」这种通用话术，**不要输出「暂无相关知识」**，\n"
            "   直接说「具体顾问名单见下方推荐」即可——人数和背景由顾问模块回答\n"
            "5. 只有当片段与问题**完全无关**（比如问理赔却给产品介绍）时，才回复：暂无该问题的知识\n\n"
            f"用户问题：{query}\n\n知识片段：\n{context}"
        )
        try:
            resp = await self.llm.ainvoke([{"role": "user", "content": prompt}])
            return (resp.content if hasattr(resp, "content") else str(resp)).strip()
        except Exception:
            return (docs[0].get("content") or "")[:300]
