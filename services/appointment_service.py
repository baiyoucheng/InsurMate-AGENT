"""
预约服务层

职责：
1. 封装预约相关的数据库操作
2. 处理预约业务逻辑
3. 提供预约相关的数据服务
"""

import time
from typing import Dict, Any, List, Optional
from datetime import datetime
from db.db_router import DatabaseRouter
import logging

logger = logging.getLogger(__name__)

class AppointmentService:
    """预约服务类"""
    
    def __init__(self, db_path: str = None):
        self.db_router = DatabaseRouter(db_path)
        self.technician_repo = self.db_router.technicians
    
    def save_appointment(self, technician_id: str, start_time: datetime, 
                        end_time: datetime, appointment_history: Dict[str, Any], 
                        session_id: str) -> bool:
        """保存预约信息到数据库"""
        try:
            # 保存前再确认一次时段未被占用。
            # 选人阶段查过 is_technician_available，但"确认→下单"之间用户可能等了一会儿，
            # 期间同一顾问的档期可能已被另一单占用（并发 / 用户重复确认）。
            # 少了这道兜底，就会出现"同一顾问同一时段两笔预约"。
            if not self.is_technician_available(int(technician_id), start_time, end_time):
                logger.warning(
                    f"预约冲突：顾问 {technician_id} 在 {start_time}~{end_time} 已被占用，拒绝重复下单"
                )
                return False

            appointment_id = int(time.time() * 1000)
            
            # 保存预约到数据库
            self.technician_repo.add_schedule(
                technician_id=int(technician_id),
                start_time=start_time,
                end_time=end_time,
                status="busy",
                appointment_id=appointment_id
            )
            
            logger.info(f"预约信息已保存到数据库：顾问ID={technician_id}, 时间={start_time} 到 {end_time}, 预约ID={appointment_id}")
            return True
            
        except Exception as e:
            logger.error(f"保存预约信息到数据库失败：{e}")
            return False
    
    def get_technician_by_id(self, technician_id: int) -> Optional[Dict[str, Any]]:
        """根据ID获取顾问信息"""
        try:
            return self.technician_repo.get_technician_by_id(technician_id)
        except Exception as e:
            logger.error(f"获取顾问信息失败：{e}")
            return None
    
    def get_technician_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """根据姓名获取顾问信息"""
        try:
            return self.technician_repo.get_technician_by_name(name)
        except Exception as e:
            logger.error(f"获取顾问信息失败：{e}")
            return None
    
    def get_all_technicians(self) -> List[Dict[str, Any]]:
        """获取所有顾问信息"""
        try:
            return self.technician_repo.get_all_technicians()
        except Exception as e:
            logger.error(f"获取顾问列表失败：{e}")
            return []
    
    def get_technicians_by_gender(self, gender: str) -> List[Dict[str, Any]]:
        """根据性别获取顾问信息"""
        try:
            return self.technician_repo.get_technicians_by_gender(gender)
        except Exception as e:
            logger.error(f"根据性别获取顾问信息失败：{e}")
            return []
    
    def get_technician_schedules(self, technician_id: int, date) -> List[Dict[str, Any]]:
        """获取顾问排班信息"""
        try:
            return self.technician_repo.get_technician_schedules(technician_id, date)
        except Exception as e:
            logger.error(f"获取顾问排班信息失败：{e}")
            return []
    
    def is_technician_available(self, technician_id: int, start_time: datetime, end_time: datetime) -> bool:
        """检查顾问是否可用"""
        try:
            return self.technician_repo.is_technician_available(technician_id, start_time, end_time)
        except Exception as e:
            logger.error(f"检查顾问可用性失败：{e}")
            return False
    
    def add_technician(self, name: str, gender: str = None, strength: str = None) -> Optional[int]:
        """添加新顾问"""
        try:
            return self.technician_repo.add_technician(name, gender, strength)
        except Exception as e:
            logger.error(f"添加顾问失败：{e}")
            return None
    
    def get_all_strengths(self) -> List[str]:
        """获取所有顾问的专长列表"""
        try:
            return self.technician_repo.get_all_strengths()
        except Exception as e:
            logger.error(f"获取顾问专长列表失败：{e}")
            return []
