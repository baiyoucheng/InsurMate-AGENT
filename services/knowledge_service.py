# services/knowledge_service.py

import numpy as np
import faiss
from typing import List, Dict, Tuple, Optional
from db.db_router import DatabaseRouter
from .text_embedding import embed_input
import logging

logger = logging.getLogger(__name__)

class KnowledgeService:
    """知识库服务类 - 结合数据库存储和向量检索"""
    
    def __init__(self, db_path: str = None):
        # 使用统一的DatabaseRouter，符合架构设计
        self.db_router = DatabaseRouter(db_path)
        self.db = self.db_router.knowledge  # 通过router访问knowledge repository
        self.index = None
        self.document_ids = []  # 维护文档ID与索引位置的映射
        self.initialized = False
        self.last_search_mode = "none"  # 最近一次检索方式: vector / keyword
        
        # 默认保险知识库内容（对照 Prism 电话中心知识库校准，仅作 Prism 不可用时的降级兜底）
        self.default_knowledge = [
            {
                "content": "海保人寿客服热线为400-898-0899；优加健保服务电话为400-898-1618；龙腾出行服务电话为020-38391561。",
                "category": "服务渠道",
                "keywords": ["客服", "热线", "电话", "400-898-0899", "优加健保", "龙腾出行"],
                "source": "kb_callcenter"
            },
            {
                "content": "海保人寿主要产品包括：重疾险、百万医疗险、定期寿险、终身寿险、年金险、意外险、车险等，可根据客户需求灵活搭配保障方案。",
                "category": "产品体系",
                "keywords": ["产品", "险种", "重疾险", "医疗险", "寿险", "年金险", "意外险", "车险"],
                "source": "kb_callcenter"
            },
            {
                "content": "我们的保险顾问均持有保险从业资格证书，可根据客户家庭状况、收入水平和风险偏好量身定制保障方案。",
                "category": "顾问团队",
                "keywords": ["顾问", "资质", "资格", "专业", "从业", "经验"],
                "source": "public"
            },
            {
                "content": "海保人寿保险股份有限公司成立于2018年5月30日，总部位于海南省海口市龙华区滨海大道105号百方广场23层，是首家在海南自由贸易港设立总部的全国性寿险法人机构。公司由海马投资集团等多家企业共同发起设立，2026年1月完成增资10亿元后注册资本变更为25亿元人民币。",
                "category": "公司信息",
                "keywords": ["海保人寿", "总部", "海口", "海南", "成立时间", "2018", "注册资本", "25亿", "百方广场", "海南自贸港"],
                "source": "public"
            },
            {
                "content": "海保人寿经营范围涵盖人寿保险、健康保险、意外伤害保险等人身保险业务及再保险业务。公司以海南为总部基地，面向全国开展业务，可提供线上及线下面对面咨询服务。具体网点地址与营业时间请致电客服热线确认。",
                "category": "公司信息",
                "keywords": ["经营范围", "人寿保险", "健康保险", "意外险", "网点", "分支机构", "营业时间", "地址"],
                "source": "public"
            },
            {
                "content": "重疾险保障范围：依据《重大疾病保险的疾病定义使用规范（2020年修订版）》，法定重疾由旧版25种增至28种，新增严重慢性呼吸衰竭、严重克罗恩病、严重溃疡性结肠炎。注意早期甲状腺癌不再按重疾赔付；原位癌与交界性肿瘤被剔出轻度恶性肿瘤保障范围（除非产品单独增加）。海保人寿提供重疾择优理赔方案：2020年11月5日及以后首次确诊重疾的客户，可在2007版与2020版定义中择优选择赔付依据。",
                "category": "产品介绍",
                "keywords": ["重疾险", "重大疾病", "28种", "2020新规", "甲状腺癌", "原位癌", "择优理赔", "保障范围"],
                "source": "kb_callcenter"
            },
            {
                "content": "轻症保障：2020版新规新增3种必保轻症——恶性肿瘤-轻度、较轻急性心肌梗死、轻度脑中风后遗症（永久性功能障碍），必保轻症赔付比例上限为30%。",
                "category": "产品介绍",
                "keywords": ["轻症", "必保轻症", "30%", "赔付比例", "恶性肿瘤轻度", "心肌梗死", "脑中风后遗症"],
                "source": "kb_callcenter"
            },
            {
                "content": "百万医疗险为医疗费用报销型产品，覆盖住院医疗、特殊门诊、门诊手术等费用，通常设有年度免赔额（常见1万元），社保报销后按约定比例赔付。具体保额、免赔额与赔付比例以产品条款为准。",
                "category": "产品介绍",
                "keywords": ["百万医疗", "医疗险", "住院", "免赔额", "报销", "保额"],
                "source": "kb_callcenter"
            },
            {
                "content": "年金险是一种长期理财型保险，按约定年龄开始领取年金，可用作养老规划或子女教育金，具有强制储蓄与稳健增值功能。",
                "category": "产品介绍",
                "keywords": ["年金险", "养老", "教育金", "理财", "领取", "储蓄"],
                "source": "public"
            },
            {
                "content": "理赔时效：收到保险金给付申请书及合同约定的证明和资料后，5日内作出核定；情形复杂的，30日内作出核定。若超过30日未给出理赔结论，除支付保险金外，自第31日起按超过天数赔偿受益人利息损失（按公示利率单利计算，不低于同期银行活期存款基准利率）。",
                "category": "理赔服务",
                "keywords": ["理赔", "时效", "核定", "5日", "30日", "利息", "结案"],
                "source": "kb_callcenter"
            },
            {
                "content": "退保/犹豫期退保：申请人为投保人，可通过电话或线下办理。犹豫期内退保全额退还已交保费；犹豫期后退保按现金价值退还，可能产生损失。电话申请需原电话拨打并退回原缴费账户；通常仅支持退保金额小于1万元、总保费不超过20万元的保单。实际操作以保全审核为准。",
                "category": "保单政策",
                "keywords": ["犹豫期", "退保", "保费", "现金价值", "保全", "退保条件"],
                "source": "kb_callcenter"
            }
        ]

    async def initialize(self):
        """初始化知识库服务"""
        try:
            # 检查数据库中是否已有数据
            existing_docs = self.db.get_all_documents()
            
            if not existing_docs:
                logger.info("数据库为空，初始化默认知识库")
                await self._create_default_knowledge()
            else:
                logger.info(f"从数据库加载了 {len(existing_docs)} 条知识")
            
            # 构建向量索引
            await self._build_vector_index()
            self.initialized = True
            logger.info("知识库服务初始化完成")
            
        except Exception as e:
            logger.error(f"知识库服务初始化失败: {e}")
            raise

    async def _create_default_knowledge(self):
        """创建默认知识库"""
        for knowledge in self.default_knowledge:
            try:
                # 生成嵌入向量
                text_for_embedding = f"{knowledge['content']} {' '.join(knowledge['keywords'])}"
                embedding = embed_input(text_for_embedding)
                
                # 保存到数据库
                self.db.add_document(
                    content=knowledge['content'],
                    category=knowledge['category'],
                    keywords=knowledge['keywords'],
                    embedding=embedding
                )
                logger.debug(f"添加默认知识: {knowledge['content'][:50]}...")
                
            except Exception as e:
                logger.error(f"添加默认知识失败: {e}")

    async def _build_vector_index(self):
        """构建向量索引"""
        try:
            documents = self.db.get_all_documents()
            if not documents:
                logger.warning("没有文档可用于构建索引")
                return

            embeddings = []
            self.document_ids = []
            
            for doc in documents:
                if doc.get('embedding'):
                    embeddings.append(doc['embedding'])
                    self.document_ids.append(doc['id'])
                else:
                    # 如果没有嵌入向量，生成一个
                    logger.warning(f"文档 {doc['id']} 缺少嵌入向量，正在生成...")
                    text_for_embedding = f"{doc['content']} {' '.join(doc.get('keywords', []))}"
                    embedding = embed_input(text_for_embedding)
                    
                    # 更新数据库
                    self.db.update_document(doc['id'], embedding=embedding)
                    
                    embeddings.append(embedding)
                    self.document_ids.append(doc['id'])

            if embeddings:
                # 创建FAISS索引
                embeddings_array = np.array(embeddings).astype('float32')
                dimension = embeddings_array.shape[1]
                self.index = faiss.IndexFlatIP(dimension)  # 内积相似度
                self.index.add(embeddings_array)
                logger.info(f"构建向量索引完成，包含 {len(embeddings)} 个向量")
            else:
                logger.warning("没有有效的嵌入向量，无法构建索引")

        except Exception as e:
            logger.error(f"构建向量索引失败: {e}")
            raise

    async def search(self, query: str, top_k: int = 3, category: str = None) -> List[Dict]:
        """搜索相关文档（向量优先，索引不可用时降级关键词匹配）"""
        if not self.initialized or self.index is None:
            logger.warning("知识库服务未初始化或索引不可用，降级关键词检索")
            self.last_search_mode = "keyword"
            return self._keyword_search(query, top_k, category)

        try:
            # 生成查询的嵌入向量
            query_embedding = embed_input(query)
            if query_embedding is None:
                logger.warning("Embedding 不可用，降级关键词检索")
                self.last_search_mode = "keyword"
                return self._keyword_search(query, top_k, category)
            query_array = np.array([query_embedding]).astype('float32')
            
            # 向量搜索
            scores, indices = self.index.search(query_array, min(top_k * 2, len(self.document_ids)))  # 多检索一些候选
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.document_ids):
                    doc_id = self.document_ids[idx]
                    doc = self.db.get_document(doc_id)
                    
                    if doc:
                        # 如果指定了分类过滤
                        if category and doc.get('category') != category:
                            continue
                            
                        doc['score'] = float(score)
                        doc['rank'] = len(results) + 1
                        results.append(doc)
                        
                        # 达到所需数量就停止
                        if len(results) >= top_k:
                            break
            
            # 向量检索无结果时也降级
            if results:
                self.last_search_mode = "vector"
                return results
            self.last_search_mode = "keyword"
            return self._keyword_search(query, top_k, category)
            
        except Exception as e:
            logger.error(f"搜索知识库失败: {e}，降级关键词检索")
            self.last_search_mode = "keyword"
            return self._keyword_search(query, top_k, category)

    def _keyword_search(self, query: str, top_k: int = 3, category: str = None) -> List[Dict]:
        """
        关键词降级检索（无需 embedding）：对库内文档（或内置默认知识）做关键词命中打分。
        用于 embedding 服务不可用或索引未建好的场景，保证 RAG 链路可用。
        """
        try:
            docs = self.get_all_documents() or []
        except Exception:
            docs = []
        if not docs:
            docs = [
                {"id": i, "content": d["content"], "category": d["category"],
                 "keywords": d.get("keywords", [])}
                for i, d in enumerate(self.default_knowledge, 1)
            ]

        import re
        tokens, seen = [], set()
        for m in re.findall(r"[\u4e00-\u9fa5]{2,}", query or ""):
            for size in (4, 3, 2):
                for i in range(len(m) - size + 1):
                    t = m[i:i + size]
                    if t not in seen:
                        seen.add(t)
                        tokens.append(t)
        for m in re.findall(r"[A-Za-z]{2,}", query or ""):
            if m.lower() not in seen:
                seen.add(m.lower())
                tokens.append(m.lower())

        scored = []
        for doc in docs:
            if category and doc.get("category") != category:
                continue
            text = f"{doc.get('content','')} {' '.join(map(str, doc.get('keywords') or []))}"
            score = sum(1 for t in tokens if t in text)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for rank, (score, doc) in enumerate(scored[:top_k], 1):
            d = dict(doc)
            d["score"] = float(score)
            d["rank"] = rank
            results.append(d)
        return results

    async def add_document(self, content: str, category: str, keywords: List[str] = None) -> bool:
        """添加新文档"""
        try:
            if keywords is None:
                keywords = []
            
            # 生成嵌入向量
            text_for_embedding = f"{content} {' '.join(keywords)}"
            embedding = embed_input(text_for_embedding)
            
            # 保存到数据库
            doc_id = self.db.add_document(content, category, keywords, embedding)
            
            # 重建索引
            await self._build_vector_index()
            
            logger.info(f"成功添加文档 {doc_id}: {content[:50]}...")
            return True
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            return False

    async def update_document(self, doc_id: int, content: str = None, category: str = None, keywords: List[str] = None) -> bool:
        """更新文档"""
        try:
            # 如果更新了内容或关键词，需要重新生成嵌入向量
            embedding = None
            if content is not None or keywords is not None:
                # 获取当前文档信息
                current_doc = self.db.get_document(doc_id)
                if not current_doc:
                    return False
                
                # 使用新值或保持原值
                final_content = content if content is not None else current_doc['content']
                final_keywords = keywords if keywords is not None else current_doc.get('keywords', [])
                
                # 生成新的嵌入向量
                text_for_embedding = f"{final_content} {' '.join(final_keywords)}"
                embedding = embed_input(text_for_embedding)
            
            # 更新数据库
            success = self.db.update_document(doc_id, content, category, keywords, embedding)
            
            if success and embedding is not None:
                # 重建索引
                await self._build_vector_index()
            
            return success
            
        except Exception as e:
            logger.error(f"更新文档失败: {e}")
            return False

    async def delete_document(self, doc_id: int, soft_delete: bool = True) -> bool:
        """删除文档"""
        try:
            success = self.db.delete_document(doc_id, soft_delete)
            
            if success:
                # 重建索引
                await self._build_vector_index()
            
            return success
            
        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            return False

    def get_all_documents(self, include_inactive: bool = False) -> List[Dict]:
        """获取所有文档"""
        return self.db.get_all_documents(include_inactive)

    def get_document(self, doc_id: int) -> Dict:
        """获取指定文档"""
        return self.db.get_document(doc_id)

    def get_all_categories(self) -> List[str]:
        """获取所有分类"""
        return self.db.get_all_categories()

    def get_documents_count(self) -> int:
        """获取文档总数"""
        return self.db.get_documents_count()

    def search_by_category(self, category: str) -> List[Dict]:
        """按分类搜索文档"""
        return self.db.search_documents_by_category(category)

    def search_by_keywords(self, keywords: List[str]) -> List[Dict]:
        """按关键词搜索文档"""
        return self.db.search_documents_by_keywords(keywords)
