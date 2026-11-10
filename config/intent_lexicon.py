"""
跨域意图词典 —— 单一来源

为什么单独抽出来（真实 bug 记录）：
TaskClassifier._BOOKING_KW 与 KnowledgeWorkerSubAgent._BOOKING_FRAGMENTS 曾各自手写一份，
下游有「约一个」，上游没有，于是「年金险有哪些？约一个相关顾问」这类真跨域请求在上游
规则层直接弃权（return None），把判断权让给 LLM；LLM 判成 appointment，于是跨域编排从未触发。

现在两条链路都从这里取词，改一处即全局生效，不会再漂移。
"""

from typing import Iterable

# ---------------- 预约意图片段 ----------------
# 命中即认为"有预约意图"。注意 "约个" 不能覆盖 "约一个"/"约一约"，
# 必须把变体显式列出（这正是本次 bug 的成因）。
BOOKING_FRAGMENTS = (
    "预约",
    "帮我约", "帮忙约", "顺便帮我约", "顺便约", "去约", "能约", "能不能约",
    "约个", "约一个", "约一", "约上", "约一下", "约一下儿",
    "有空", "有空吗", "有空么", "档期", "面谈", "见一面", "安排预约",
)

# 派生规则用：出现「约」且出现下列词之一，也算预约意图
# （不把「咨询」放进来——"预约XX咨询"是单域，险种只是 project 槽位）
BOOKING_COMPANION_WORDS = ("顾问", "面谈")

# ---------------- 三类信息源 ----------------
#
# 复合任务的本质：**这句话需要从几个不同的数据源取信息**。
# 每个源背后是一个 worker，源数 ≥2 就必须并行编排——单域 Agent 只能答一半。
#
#   ① 知识库（products/terms/claims/company）      → KnowledgeWorker
#   ② 顾问资料（technicians 表：姓名/性别/专长）    → TechnicianWorker
#   ③ 顾问档期（schedules 表：忙闲/值班/排班）      → TechnicianWorker
#
# 典型组合（都要判 composite）：
#   知识 + 顾问资料： 「年金险有哪些？相关顾问有谁」
#   知识 + 顾问档期： 「重疾险保什么？张伟这周有空吗」
#   顾问资料 + 档期： 「张伟擅长什么？他有空吗」   ← 两个不同表
#   知识 + 知识(不同子域)： 「重疾险和医疗险有什么区别」→ 同一源，仍单域
#   知识 + 预约动作： 「重疾险保什么？顺便帮我约个顾问」

# ① 产品/条款类（知识库）
PRODUCT_KNOWLEDGE_KEYWORDS = (
    # 产品名
    "重疾险", "医疗险", "百万医疗", "年金险", "意外险", "寿险", "定期寿", "终身寿",
    "增额终身寿", "车险", "财产险", "雇主责任险", "团体健康险",
    # 条款与保障
    "保障", "条款", "理赔", "免赔额", "犹豫期", "保什么", "保不保", "赔付",
    "保障范围", "责任免除", "现金价值",
    # 费用与对比
    "多少钱", "保费", "区别", "对比", "怎么样", "有什么", "有什么用", "特点", "作用", "用途",
    # 流程与公司
    "材料", "在哪", "哪里", "网点", "营业时间", "地址",
)

# ② 顾问资料（technicians 表）—— 问"这个人是谁、会什么"
ADVISOR_PROFILE_KEYWORDS = (
    "擅长", "专长", "专业背景", "资质", "从业", "经验", "简历",
    "哪个顾问", "哪些顾问", "几位顾问", "顾问有谁", "相关顾问", "顾问团队", "推荐个顾问",
)

# ③ 顾问档期（schedules 表）—— 问"这个人什么时候有空"
ADVISOR_SCHEDULE_KEYWORDS = (
    "档期", "值班", "排班", "空闲", "有空", "没空", "约满", "忙不忙", "什么时候有时间",
)

# 兜底："顾问"这个泛词 —— 不单独构成任何一个源（太宽），只在有别的信号时起辅助作用
ADVISOR_GENERIC_WORDS = ("顾问",)

# 兼容旧引用：知识特征 = 产品 ∪ 顾问（两类都算"知识问句"，供切分/检索用）
ADVISOR_KEYWORDS = ADVISOR_PROFILE_KEYWORDS + ADVISOR_SCHEDULE_KEYWORDS
KNOWLEDGE_KEYWORDS = PRODUCT_KNOWLEDGE_KEYWORDS + ADVISOR_KEYWORDS

# 数据源标识
SOURCE_KNOWLEDGE = "knowledge"
SOURCE_ADVISOR_PROFILE = "advisor_profile"
SOURCE_ADVISOR_SCHEDULE = "advisor_schedule"

QUESTION_WORDS = ("什么", "怎么", "多少", "哪些", "哪家", "是否", "吗", "如何", "为什么", "谁")


def has_booking_intent(text: str) -> bool:
    """是否含预约意图：片段命中，或「约」与顾问/面谈同现（覆盖「约一个」这类插字变体）"""
    text = text or ""
    if any(frag in text for frag in BOOKING_FRAGMENTS):
        return True
    return "约" in text and any(w in text for w in BOOKING_COMPANION_WORDS)


def has_knowledge_intent(text: str) -> bool:
    """是否含知识问句特征（产品知识或顾问属性，任一类都算）"""
    text = text or ""
    return any(kw in text for kw in KNOWLEDGE_KEYWORDS)


def has_product_question(text: str) -> bool:
    """
    是否在**问**产品/条款（而不只是提到了险种名）。

    关键区分：
      「重疾险保什么？」                  → 在问产品    ✓
      「帮我预约孙立，明天下午2点，30分钟，重疾险」
                                        → 险种只是预约的项目槽位，不是提问  ✗

    旧实现只看"文中是否出现产品词"，于是带险种名的预约请求被误判成
    "知识+预约"的复合任务，直接走了知识问答，预约流程完全没进去
    （实测：「帮我预约孙立…重疾险」被答成重疾险条款介绍，假顾问名没被校验）。
    """
    text = text or ""
    if not any(kw in text for kw in PRODUCT_KNOWLEDGE_KEYWORDS):
        return False
    # 必须带疑问特征，才算"在问"
    # 注意 QUESTION_WORDS 里有"哪里"，但"你们网点在哪"用的是"在哪"，
    # 所以要显式补上这几个地点疑问词。
    location_question = any(q in text for q in ("在哪", "哪里", "哪儿", "地址", "几点", "营业时间"))
    if has_question_shape(text) or location_question:
        return True
    # 或者是在表达保障需求（"只考虑保障型"、"给孩子买保险"），
    # 这虽然不是问句，但同样需要知识库判断产品类型
    demand_markers = ("只考虑", "不考虑", "想要", "想买", "给孩子", "给家人",
                      "保障型", "理财型", "预算")
    return any(m in text for m in demand_markers)


def has_advisor_profile_question(text: str) -> bool:
    """是否在问顾问资料（擅长/专长/资质/有谁）—— 对应 technicians 表"""
    text = text or ""
    return any(kw in text for kw in ADVISOR_PROFILE_KEYWORDS)


def has_advisor_schedule_question(text: str) -> bool:
    """是否在问顾问档期（有空/档期/值班/排班）—— 对应 schedules 表"""
    text = text or ""
    return any(kw in text for kw in ADVISOR_SCHEDULE_KEYWORDS)


def has_advisor_question(text: str) -> bool:
    """是否在问顾问（资料或档期，任一类都算）"""
    return has_advisor_profile_question(text) or has_advisor_schedule_question(text)


def detect_sources(text: str) -> set:
    """
    判断这句话需要从哪几个数据源取信息，返回源集合。

    每个源 = 一个 worker。集合大小 ≥2 就需要并行编排。
    """
    sources = set()
    if has_product_question(text):
        sources.add(SOURCE_KNOWLEDGE)
    if has_advisor_profile_question(text):
        sources.add(SOURCE_ADVISOR_PROFILE)
    if has_advisor_schedule_question(text):
        sources.add(SOURCE_ADVISOR_SCHEDULE)
    return sources


def needs_multi_source(text: str) -> bool:
    """
    是否需要多源并行：需要 ≥2 个不同数据源。

    覆盖的组合（面试可讲）：
      知识 + 顾问资料： 「年金险有哪些？相关顾问有谁」
      知识 + 顾问档期： 「重疾险保什么？张伟这周有空吗」
      顾问资料 + 档期： 「张伟擅长什么？他有空吗」   ← 两个不同表，必须并行
    单个源仍走单域：
      「重疾险保什么」           只查知识库
      「张伟擅长什么」           只查 technicians
      「他这周五有空吗」         只查 schedules
    """
    return len(detect_sources(text)) >= 2


def has_booking_action(text: str) -> bool:
    """
    是否在**要求下单**（而不只是问档期）。

    区分很重要：
      「他这周五下午有空吗」    → 问信息，不是下单
      「帮我约张伟明天下午3点」 → 要下单

    旧实现 has_booking_intent 把"有空/档期"也算预约意图，
    于是「张伟擅长什么？他有空吗」被误判成"知识+预约"的复合任务。
    """
    text = text or ""
    action_frags = (
        "预约", "帮我约", "帮忙约", "帮我订", "去约", "能约", "能不能约",
        "约个", "约一个", "约一约", "约上", "约一下", "安排预约", "安排一下",
        "见一面", "面谈一下", "就约", "想约", "我要约",
        # 组合式说法："对比一下再约张伟" / "顺便约上"
        "再约", "顺便约", "然后约", "接着约", "再帮我约", "约张伟", "约李",
    )
    return any(frag in text for frag in action_frags)


def has_question_shape(text: str) -> bool:
    """是否具备问句形态（问号或疑问词）"""
    text = text or ""
    if text.count("？") + text.count("?") > 0:
        return True
    return any(q in text for q in QUESTION_WORDS)


def strip_booking_fragments(text: str) -> str:
    """
    剥掉预约意图片段，只留下知识问句（用于检索，避免预约意图稀释语义）。

    例："重疾险保什么？顺便帮我约个顾问" → "重疾险保什么？"
    """
    text = text or ""
    for frag in BOOKING_FRAGMENTS:
        idx = text.find(frag)
        while idx >= 0:
            text = text[:idx] + text[idx + len(frag):]
            idx = text.find(frag)
    return text.strip(" 的个，,、；;。")




def iter_booking_fragments() -> Iterable[str]:
    """遍历预约片段（供调试/展示）"""
    return iter(BOOKING_FRAGMENTS)
