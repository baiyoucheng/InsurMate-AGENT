"""
Skill 管理器 — Agent 运行时按需发现/加载/调用业务 skill

设计参考（面试可讲）：
- 仿 Claude Code 的 skill 机制：skills/<name>/SKILL.md，带 frontmatter（name/description/when_to_use/tools）
- 渐进式披露：先只读 frontmatter 做匹配（便宜），命中后才加载完整正文注入 prompt（省 token）
- 匹配策略：关键词规则（快、可解释）+ 可选 LLM 判定（准、贵）

与 .github/skills/ 的区别：
- .github/skills/ 是开发/面试辅助 skill（写简历、模拟面试），不参与运行时
- skills/ 是 Agent 运行时业务 skill，由 SkillManager 加载
"""

import os
import re
from typing import Dict, Any, List, Optional

DEFAULT_SKILLS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills"
)


class SkillManager:
    """发现、解析、匹配、加载业务 skill"""

    def __init__(self, skills_dir: str = DEFAULT_SKILLS_DIR):
        self.skills_dir = skills_dir
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    # ---------------- 发现与解析 ----------------

    def _load_all(self) -> None:
        """扫描 skills/ 下所有 SKILL.md，解析 frontmatter（不读正文，渐进式披露）"""
        if not os.path.isdir(self.skills_dir):
            return
        for name in sorted(os.listdir(self.skills_dir)):
            skill_file = os.path.join(self.skills_dir, name, "SKILL.md")
            if not os.path.isfile(skill_file):
                continue
            meta = self._parse_frontmatter(skill_file)
            if not meta:
                continue
            meta.setdefault("name", name)
            meta["path"] = skill_file
            meta["_body_loaded"] = False
            meta.setdefault("_body", "")
            self._cache[meta["name"]] = meta

    @staticmethod
    def _parse_frontmatter(path: str) -> Optional[Dict[str, Any]]:
        """解析 SKILL.md 的 YAML frontmatter（极简解析，避免引入 pyyaml 依赖）"""
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except OSError:
            return None

        m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", content, re.S)
        if not m:
            return {"_raw": content, "description": ""}

        fm_text, body = m.group(1), m.group(2)
        meta: Dict[str, Any] = {"_body": body}
        current_list_key = None
        for raw_line in fm_text.splitlines():
            line = raw_line.rstrip()
            if not line.strip() or line.strip().startswith("#"):
                continue
            # 列表项 "- xxx"
            if line.lstrip().startswith("- "):
                if current_list_key:
                    meta.setdefault(current_list_key, []).append(line.lstrip()[2:].strip())
                continue
            kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
            if kv:
                key, value = kv.group(1), kv.group(2).strip()
                if value == "":
                    current_list_key = key
                    meta[key] = []
                else:
                    current_list_key = None
                    meta[key] = value.strip('"').strip("'")
        return meta

    # ---------------- 匹配 ----------------

    def _keywords(self, name: str, meta: Dict[str, Any]) -> List[str]:
        """提取匹配关键词：优先用 frontmatter 的 keywords 字段（最准），否则从文本里抽"""
        explicit = meta.get("keywords")
        if explicit:
            return [str(k) for k in explicit if str(k).strip()]

        words: List[str] = []
        for key in ("name", "description"):
            value = meta.get(key, "")
            if isinstance(value, str) and value:
                words.extend(re.findall(r"[\u4e00-\u9fa5]{2,8}|[A-Za-z]{3,}", value))
        for item in meta.get("when_to_use", []) or []:
            words.extend(re.findall(r"[\u4e00-\u9fa5]{2,8}|[A-Za-z]{3,}", str(item)))
        seen, out = set(), []
        for w in words:
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out

    def match(self, task: str, threshold: int = 1) -> List[Dict[str, Any]]:
        """
        关键词匹配（便宜、可解释）。返回按命中数降序的 skill 元数据列表。
        """
        hits: List[Dict[str, Any]] = []
        for name, meta in self._cache.items():
            score = 0
            for kw in self._keywords(name, meta):
                if kw and kw in task:
                    score += 1
            if score >= threshold:
                hits.append({**meta, "match_score": score})
        hits.sort(key=lambda x: x["match_score"], reverse=True)
        return hits

    # ---------------- 加载 ----------------

    def load_body(self, name: str) -> str:
        """命中后加载完整正文（渐进式披露第二步）"""
        meta = self._cache.get(name)
        if not meta:
            return ""
        if not meta.get("_body_loaded"):
            meta["_body_loaded"] = True
        return meta.get("_body", "")

    def get_prompt_fragment(self, task: str, max_skills: int = 1) -> str:
        """
        为给定任务生成要注入 prompt 的 skill 片段。
        没有匹配时返回空字符串（不干扰原流程）。
        """
        matched = self.match(task)[:max_skills]
        if not matched:
            return ""
        parts = ["\n\n## 可参考的技能指引（按需遵循）\n"]
        for meta in matched:
            body = self.load_body(meta["name"])
            parts.append(f"### Skill: {meta.get('name')}\n{body}\n")
        return "".join(parts)

    def list_skills(self) -> List[Dict[str, Any]]:
        """列出全部 skill 元数据（供调试/页面展示）"""
        return [
            {k: v for k, v in meta.items() if not k.startswith("_")}
            for meta in self._cache.values()
        ]
