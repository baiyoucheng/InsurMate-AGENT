"""
数据库配置模块
"""
import os
from typing import Optional

DEFAULT_DB_URL = 'sqlite:///data/insurmate.db'


def get_db_url() -> str:
    """
    统一解析数据库 URL（优先级从高到低）：
      1. INSURMATE_DB_PATH  —— 测试专用，指向临时文件
      2. DATABASE_URL       —— 生产/开发配置
      3. DEFAULT_DB_URL     —— 内置默认

    所有需要数据库路径的类都应使用 `db_path: str = None` + 函数内调用本函数，
    避免默认参数在定义时求值导致环境变量失效（这是旧测试隔离失效的根因）。
    """
    test_path = os.getenv('INSURMATE_DB_PATH')
    if test_path:
        if test_path.startswith('sqlite:'):
            return test_path
        return f'sqlite:///{test_path}'
    return os.getenv('DATABASE_URL', DEFAULT_DB_URL)


class DatabaseConfig:
    """数据库配置类"""
    
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or get_db_url()
        self.echo = os.getenv('DB_ECHO', 'false').lower() == 'true'
        self.pool_size = int(os.getenv('DB_POOL_SIZE', '10'))
        self.max_overflow = int(os.getenv('DB_MAX_OVERFLOW', '20'))
    
    @property
    def connection_string(self) -> str:
        """获取数据库连接字符串"""
        return self.db_path
    
    @property
    def is_sqlite(self) -> bool:
        """判断是否为SQLite数据库"""
        return self.db_path.startswith('sqlite')
    
    def get_engine_kwargs(self) -> dict:
        """获取数据库引擎参数"""
        kwargs = {
            'echo': self.echo,
        }
        
        # SQLite不支持连接池
        if not self.is_sqlite:
            kwargs.update({
                'pool_size': self.pool_size,
                'max_overflow': self.max_overflow,
            })
        
        return kwargs

# 全局数据库配置实例
db_config = DatabaseConfig()
