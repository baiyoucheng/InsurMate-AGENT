from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime
from datetime import datetime

Base = declarative_base()

class Technician(Base):
    __tablename__ = 'technicians'
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)
    gender = Column(String, nullable=True)      # 新增性别字段
    strength = Column(String, nullable=True)    # 专业领域
    schedules = relationship("TechnicianSchedule", back_populates="technician", cascade="all, delete-orphan")

class TechnicianSchedule(Base):
    __tablename__ = 'technician_schedules'
    id = Column(Integer, primary_key=True)
    technician_id = Column(Integer, ForeignKey('technicians.id'))
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=False)
    status = Column(String, nullable=False)  # 'busy' or 'free'
    appointment_id = Column(Integer, nullable=True)
    technician = relationship("Technician", back_populates="schedules")

class KnowledgeDocument(Base):
    __tablename__ = 'knowledge_documents'
    id = Column(Integer, primary_key=True)
    content = Column(Text, nullable=False)
    category = Column(String, nullable=False)
    keywords = Column(JSON, nullable=True)  # 存储关键词列表
    embedding = Column(JSON, nullable=True)  # 存储嵌入向量
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Integer, default=1)  # 软删除标记

class UserBehavior(Base):
    __tablename__ = 'user_behaviors'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')  # 单用户场景使用默认用户ID
    action_type = Column(String, nullable=False)  # 'appointment', 'consultation', 'inquiry'
    action_data = Column(JSON, nullable=True)  # 存储行为相关的详细数据
    technician_id = Column(Integer, ForeignKey('technicians.id'), nullable=True)
    session_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    technician = relationship("Technician")

class UserPreference(Base):
    __tablename__ = 'user_preferences'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')
    preference_type = Column(String, nullable=False)  # 'technician', 'time', 'service', 'duration'
    preference_value = Column(String, nullable=False)
    confidence_score = Column(Integer, default=1)  # 偏好的置信度（出现次数）
    last_updated = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class UserRecommendation(Base):
    __tablename__ = 'user_recommendations'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')
    recommendation_type = Column(String, nullable=False)  # 'technician_available', 'return_reminder', 'service_suggestion'
    content = Column(Text, nullable=False)
    technician_id = Column(Integer, ForeignKey('technicians.id'), nullable=True)
    is_sent = Column(Integer, default=0)  # 是否已发送
    created_at = Column(DateTime, default=datetime.utcnow)
    sent_at = Column(DateTime, nullable=True)
    technician = relationship("Technician")


# ==================== 记忆系统（仿 Claude Code 四层记忆 + Transcript 账本）====================

class ConversationMessage(Base):
    """
    对话账本（Transcript）—— 完整会话流水，用于恢复/回放/审计。

    与"记忆"的区别：账本保留原始事实（用户说了什么、机器人答了什么），
    记忆只保留提炼后的持久事实（用户偏好、决策、项目状态）。
    """
    __tablename__ = 'conversation_messages'
    id = Column(Integer, primary_key=True)
    session_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=False, default='default_user', index=True)
    role = Column(String, nullable=False)            # 'user' | 'assistant' | 'tool'
    content = Column(Text, nullable=False)
    agent = Column(String, nullable=True)            # 归类机器人/预约机器人/咨询机器人
    # 压缩相关：是否已被压缩进摘要、是否为摘要记录
    is_compact_summary = Column(Integer, default=0)  # 0=原始消息, 1=压缩摘要
    # Snip 相关：被裁剪时原文搬到这里，保证可恢复（修复"不可逆毁数据"）
    is_snipped = Column(Integer, default=0)          # 0=正常, 1=已裁剪
    original_content = Column(Text, nullable=True)   # Snip 前的原文
    # 分层压缩：已被某层压缩覆盖的消息不再计入有效上下文（这是"压缩真的降 token"的关键，
    # 旧实现只追加摘要不标记原文，导致每轮都重新触发压缩）
    is_compacted = Column(Integer, default=0)        # 0=仍在上下文中, 1=已被压缩覆盖
    compact_level = Column(Integer, nullable=True)   # 1=Snip 2=MicroCompact 3=Collapse 4=AutoCompact
    token_estimate = Column(Integer, nullable=True)  # 粗略 token 估算（字符数/1.6）
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class MemoryEntry(Base):
    """
    长期记忆（仿 Claude Code Memdir）—— 跨会话持久化的提炼事实。

    四类（对应笔记的 user/feedback/project/reference）：
      user      —— 用户画像（角色、偏好、风险承受能力）
      feedback  —— 用户对服务的反馈与纠正
      project   —— 进行中的事项/决策（如"客户正在对比两份重疾险"）
      reference —— 外部指针（保单号、客户经理、案例编号）
    """
    __tablename__ = 'memory_entries'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user', index=True)
    memory_type = Column(String, nullable=False)      # user / feedback / project / reference
    name = Column(String, nullable=False)             # 简短标识（kebab-case）
    description = Column(String, nullable=False)      # 一行摘要（用于召回匹配）
    content = Column(Text, nullable=False)            # 完整记忆内容
    importance = Column(Integer, default=1)           # 重要度（只在提取时按语义给出，不随重写自增）
    evidence_count = Column(Integer, default=0)       # 被重复确认的次数（区分"重要"与"常说"）
    access_count = Column(Integer, default=0)          # 被真正注入 prompt 的次数（热度，不影响排序）
    is_active = Column(Integer, default=1)            # 软删除
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
