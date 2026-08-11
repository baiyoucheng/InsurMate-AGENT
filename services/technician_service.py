# utils/ai/technician_service.py

from typing import List, Dict, Any
from db.db_router import DatabaseRouter
import logging

logger = logging.getLogger(__name__)

class TechnicianService:
    """顾问服务类 - 管理顾问数据和默认初始化"""
    
    def __init__(self):
        self.db = DatabaseRouter()
        
        # 默认保险顾问数据（10人）
        self.default_technicians = [
            {
                "name": "张伟",
                "gender": "男",
                "strength": "资深人寿保险顾问，擅长重疾险与寿险规划，10年从业经验"
            },
            {
                "name": "王强",
                "gender": "男",
                "strength": "健康险专家，精通医疗险、百万医疗险产品对比与方案设计"
            },
            {
                "name": "李娜",
                "gender": "女", 
                "strength": "财富管理顾问，擅长年金险、增额终身寿险与养老规划"
            },
            {
                "name": "赵敏",
                "gender": "女",
                "strength": "家庭保障规划师，专注于家庭综合保障方案设计与风险评估"
            },
            {
                "name": "刘洋",
                "gender": "男",
                "strength": "意外险与旅行险专家，擅长企业团险与个人意外保障配置"
            },
            {
                "name": "孙丽",
                "gender": "女",
                "strength": "少儿保险顾问，精通教育金、少儿重疾险与家庭育儿保障规划"
            },
            {
                "name": "周杰",
                "gender": "男",
                "strength": "车险与财产险顾问，擅长车险理赔咨询与家庭财产保障方案"
            },
            {
                "name": "吴婷",
                "gender": "女",
                "strength": "理赔服务专员，熟悉理赔流程、材料准备与纠纷协调"
            },
            {
                "name": "郑斌",
                "gender": "男",
                "strength": "企业保险顾问，擅长雇主责任险、团体健康险与企业风险管理"
            },
            {
                "name": "何静",
                "gender": "女",
                "strength": "高端医疗险顾问，精通私立医院直付医疗与海外医疗保障方案"
            }
        ]

    def initialize_default_technicians(self) -> bool:
        """初始化默认顾问数据"""
        try:
            # 检查是否已有顾问数据
            existing_technicians = self.db.technicians.get_all_technicians()
            
            if existing_technicians:
                logger.info(f"数据库中已有 {len(existing_technicians)} 位顾问，跳过初始化")
                return True
            
            logger.info("数据库中无顾问数据，开始初始化默认顾问")
            
            # 添加默认顾问
            for tech_data in self.default_technicians:
                try:
                    tech_id = self.db.technicians.add_technician(
                        name=tech_data['name'],
                        gender=tech_data['gender'],
                        strength=tech_data['strength']
                    )
                    logger.debug(f"添加顾问: {tech_data['name']} (ID: {tech_id})")
                    
                except Exception as e:
                    logger.error(f"添加顾问 {tech_data['name']} 失败: {e}")
                    return False
            
            # 验证初始化结果
            final_count = len(self.db.technicians.get_all_technicians())
            logger.info(f"顾问初始化完成，共添加 {final_count} 位顾问")
            return True
            
        except Exception as e:
            logger.error(f"顾问初始化失败: {e}")
            return False

    def get_all_technicians(self) -> List[Dict[str, Any]]:
        """获取所有顾问信息"""
        return self.db.technicians.get_all_technicians()

    def get_technician_by_name(self, name: str) -> Dict[str, Any]:
        """根据姓名获取顾问信息"""
        return self.db.technicians.get_technician_by_name(name)

    def get_technician_by_id(self, technician_id: int) -> Dict[str, Any]:
        """根据ID获取顾问信息"""
        return self.db.technicians.get_technician_by_id(technician_id)

    def get_technician_schedules(self, technician_id: int, date) -> List[Dict[str, Any]]:
        """获取顾问指定日期的排班信息"""
        return self.db.technicians.get_technician_schedules(technician_id, date)

    def is_technician_available(self, technician_id: int, start_time, end_time) -> bool:
        """检查顾问在指定时间段是否可用"""
        return self.db.technicians.is_technician_available(technician_id, start_time, end_time)

    def add_technician(self, name: str, gender: str = None, strength: str = None) -> int:
        """添加新顾问"""
        return self.db.technicians.add_technician(name, gender, strength)

    def get_technicians_count(self) -> int:
        """获取顾问总数"""
        technicians = self.db.technicians.get_all_technicians()
        return len(technicians)

    def get_technician_by_id(self, technician_id: int) -> Dict[str, Any]:
        """根据ID获取顾问信息"""
        return self.db.technicians.get_technician_by_id(technician_id)

    def get_technician_schedules(self, technician_id: int, date) -> List[Dict[str, Any]]:
        """获取顾问指定日期的排班信息"""
        return self.db.technicians.get_technician_schedules(technician_id, date)

    def is_technician_available(self, technician_id: int, start_time, end_time) -> bool:
        """检查顾问在指定时间段是否可用"""
        return self.db.technicians.is_technician_available(technician_id, start_time, end_time)
