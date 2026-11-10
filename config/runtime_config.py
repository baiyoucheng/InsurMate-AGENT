"""
运行时配置 — 支持前端在会话中动态调整检索策略（无需重启服务）

优先级：运行时配置（前端设置） > 环境变量 > 内置默认值
"""

import os
import threading
from typing import Dict, Any


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "true" if default else "false").lower() == "true"


class RuntimeConfig:
    """线程安全的运行时配置容器"""

    def __init__(self):
        self._lock = threading.Lock()
        self._rag = {
            "mode": os.getenv("PRISM_MODE", "normal"),
            "rewrite_query": _env_bool("PRISM_REWRITE_QUERY", False),
            "use_raptor": _env_bool("PRISM_USE_RAPTOR", False),
            "use_reasoning": _env_bool("PRISM_USE_REASONING", False),
            "agentic_on_complex": _env_bool("PRISM_AGENTIC_ON_COMPLEX", True),
            "kb_ids": os.getenv("PRISM_DEFAULT_KB_IDS", "3"),
            # 跨域编排（知识 + 预约 + 记忆 + 历史 并行）
            "composite_enabled": _env_bool("COMPOSITE_ENABLED", True),
            # 逐个子 Agent 开关（供消融实验）
            "composite_workers": {
                "knowledge": _env_bool("COMPOSITE_WORKER_KNOWLEDGE", True),
                "technician": _env_bool("COMPOSITE_WORKER_TECHNICIAN", True),
                "memory": _env_bool("COMPOSITE_WORKER_MEMORY", True),
                "history": _env_bool("COMPOSITE_WORKER_HISTORY", True),
            },
        }

    def get_rag(self) -> Dict[str, Any]:
        with self._lock:
            cfg = dict(self._rag)
            cfg["composite_workers"] = dict(self._rag.get("composite_workers", {}))
            return cfg

    def is_worker_enabled(self, name: str) -> bool:
        """查询单个子 Agent 是否启用（供 CompositeOrchestrator 与消融实验）"""
        with self._lock:
            return bool(self._rag.get("composite_workers", {}).get(name, True))

    def is_composite_enabled(self) -> bool:
        """跨域编排总开关"""
        with self._lock:
            return bool(self._rag.get("composite_enabled", True))

    def update_rag(self, **kwargs) -> Dict[str, Any]:
        """更新检索配置（只接受已知字段，忽略 None）"""
        allowed = {"mode", "rewrite_query", "use_raptor", "use_reasoning",
                   "agentic_on_complex", "kb_ids", "composite_enabled",
                   "composite_workers"}
        with self._lock:
            for k, v in kwargs.items():
                if k not in allowed or v is None:
                    continue
                if k == "composite_workers":
                    # 合并而非替换，支持只改单个子 Agent
                    merged = dict(self._rag.get("composite_workers", {}))
                    for wk, wv in (v or {}).items():
                        merged[wk] = bool(wv)
                    self._rag["composite_workers"] = merged
                elif k in ("rewrite_query", "use_raptor", "use_reasoning",
                           "agentic_on_complex", "composite_enabled"):
                    self._rag[k] = bool(v)
                elif k == "mode":
                    self._rag[k] = "agent" if str(v).lower() == "agent" else "normal"
                else:
                    self._rag[k] = str(v)
            cfg = dict(self._rag)
            cfg["composite_workers"] = dict(self._rag.get("composite_workers", {}))
            return cfg

    def reset(self) -> Dict[str, Any]:
        """恢复环境变量默认值"""
        with self._lock:
            self._rag = {
                "mode": os.getenv("PRISM_MODE", "normal"),
                "rewrite_query": _env_bool("PRISM_REWRITE_QUERY", False),
                "use_raptor": _env_bool("PRISM_USE_RAPTOR", False),
                "use_reasoning": _env_bool("PRISM_USE_REASONING", False),
                "agentic_on_complex": _env_bool("PRISM_AGENTIC_ON_COMPLEX", True),
                "kb_ids": os.getenv("PRISM_DEFAULT_KB_IDS", "3"),
                "composite_enabled": _env_bool("COMPOSITE_ENABLED", True),
                "composite_workers": {
                    "knowledge": _env_bool("COMPOSITE_WORKER_KNOWLEDGE", True),
                    "technician": _env_bool("COMPOSITE_WORKER_TECHNICIAN", True),
                    "memory": _env_bool("COMPOSITE_WORKER_MEMORY", True),
                    "history": _env_bool("COMPOSITE_WORKER_HISTORY", True),
                },
            }
            cfg = dict(self._rag)
            cfg["composite_workers"] = dict(self._rag["composite_workers"])
            return cfg


runtime_config = RuntimeConfig()
