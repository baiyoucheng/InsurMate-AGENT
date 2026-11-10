from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from ..models import Base


class SessionManager:
    """
    数据库会话管理器
    
    职责：
    1. 管理数据库连接和会话
    2. 提供统一的会话上下文管理
    3. 处理事务和异常回滚
    """
    
    def __init__(self, db_path: str = None):
        """
        初始化会话管理器
        
        Args:
            db_path: 数据库连接路径；为 None 时按优先级解析
                     INSURMATE_DB_PATH（测试）→ DATABASE_URL → 内置默认
        """
        from config.database import get_db_url
        self.db_path = db_path or get_db_url()
        self.engine = create_engine(self.db_path)
        Base.metadata.create_all(self.engine)
        self._migrate_missing_columns()
        self.Session = scoped_session(sessionmaker(bind=self.engine))

    def _migrate_missing_columns(self):
        """
        轻量迁移：为已存在的表补齐新增列。

        SQLAlchemy 的 create_all 只建缺失的表，不会 ALTER 已有表；
        新增字段（如 conversation_messages.is_snipped）在旧库上会报
        "no such column"。这里用 PRAGMA 检查并 ALTER TABLE 补齐。
        """
        from sqlalchemy import text
        # (表名, 列名, 列定义)
        migrations = [
            ("conversation_messages", "is_snipped", "INTEGER DEFAULT 0"),
            ("conversation_messages", "original_content", "TEXT"),
            # 分层压缩：标记"已被某层压缩覆盖"及其层级（1=Snip 2=Micro 3=Collapse 4=AutoCompact）
            ("conversation_messages", "is_compacted", "INTEGER DEFAULT 0"),
            ("conversation_messages", "compact_level", "INTEGER"),
            ("memory_entries", "evidence_count", "INTEGER DEFAULT 0"),
        ]
        try:
            with self.engine.connect() as conn:
                for table, column, ddl in migrations:
                    try:
                        rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
                        existing = {r[1] for r in rows}
                        if not existing:
                            continue  # 表不存在（新建库由 create_all 处理）
                        if column in existing:
                            continue
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
                        conn.commit()
                        print(f"🔧 迁移：{table}.{column} 已补齐")
                    except Exception as e:
                        print(f"⚠️ 迁移 {table}.{column} 失败: {e}")
        except Exception as e:
            print(f"⚠️ 迁移检查失败: {e}")

    @contextmanager
    def session_scope(self):
        """
        提供会话上下文管理
        
        自动处理：
        - 会话创建和关闭
        - 事务提交和回滚
        - 异常处理
        """
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def close(self):
        """关闭会话管理器"""
        self.Session.remove()
        self.engine.dispose()
