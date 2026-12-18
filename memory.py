"""结构化状态层：候选人画像、考察点覆盖表、滚动记忆、会话对象。

设计要点（对应作业案例 2.2 的教训）：背包里有什么、任务进行到哪一步这类信息
不能指望模型"读小说"记住，必须以结构化字段由代码维护，每一轮再注入上下文。
"""

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from config import DATA_DIR, MAX_FOLLOWUPS_PER_TOPIC, MEMORY_DIGEST_MAX_CHARS, PLAN_TOPIC_MAX

TOPIC_CATEGORIES = {
    "project": "项目经历",
    "skill": "技术深度",
    "behavior": "协作与动机",
    "growth": "成长与反思",
}

GRADE_BANDS = ((80, "优秀"), (70, "良好"), (60, "待提升"), (0, "需加强"))


def grade_for(score: float) -> str:
    """按平均分映射四级评级，避免出现「待定」这类没有信息量的结论。"""
    for floor, label in GRADE_BANDS:
        if score >= floor:
            return label
    return "需加强"


@dataclass
class Topic:
    """一个可被追问的考察点。由规划者从简历中拆出，之后生命周期由代码管理。"""

    id: str
    name: str
    category: str
    evidence: str = ""      # 简历中的原文依据，出题时作为锚点
    weight: int = 1         # 重要度 1-3，用于优先级排序
    asked_count: int = 0
    followup_count: int = 0
    best_score: int = 0
    weak: bool = False      # 追问后仍低分，标记为能力短板
    notes: list = field(default_factory=list)

    def label(self) -> str:
        return f"{self.name}（{TOPIC_CATEGORIES.get(self.category, self.category)}）"


@dataclass
class CoverageTable:
    """考察点覆盖表：一次面试"问过什么、覆盖到哪、哪块最弱"的唯一事实来源。"""

    topics: list = field(default_factory=list)

    def add(self, topic: Topic) -> None:
        self.topics.append(topic)

    def get(self, topic_id: str):
        for topic in self.topics:
            if topic.id == topic_id:
                return topic
        return None

    def covered(self) -> list:
        return [t for t in self.topics if t.asked_count > 0]

    def untouched(self) -> list:
        """还没问过的考点，按重要度降序。"""
        return sorted([t for t in self.topics if t.asked_count == 0], key=lambda t: -t.weight)

    def weakest(self):
        """问过但得分最低的考点，用于「补强轮」挑题。"""
        asked = [t for t in self.topics if t.asked_count > 0]
        if not asked:
            return None
        return min(asked, key=lambda t: (t.best_score, -t.weight))

    def coverage_rate(self) -> float:
        if not self.topics:
            return 0.0
        return round(len(self.covered()) / len(self.topics), 3)

    def can_followup(self, topic: Topic) -> bool:
        return topic.followup_count < MAX_FOLLOWUPS_PER_TOPIC

    def record(self, topic_id: str, score: int, followup: bool) -> None:
        topic = self.get(topic_id)
        if topic is None:
            return
        if followup:
            topic.followup_count += 1
        else:
            topic.asked_count += 1
        topic.best_score = max(topic.best_score, score)
        if followup and score < 60:
            topic.weak = True

    def snapshot(self) -> str:
        """给模型看的紧凑状态：已覆盖 / 未覆盖 / 薄弱点。"""
        lines = ["【考察点覆盖表】"]
        for topic in self.topics:
            if topic.asked_count == 0:
                lines.append(f"- [未覆盖] {topic.label()} 重要度{topic.weight}")
            else:
                flag = "短板" if topic.weak else "已覆盖"
                lines.append(
                    f"- [{flag}] {topic.label()} 追问{topic.followup_count}次 最高分{topic.best_score}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"topics": [asdict(t) for t in self.topics]}

    @classmethod
    def from_dict(cls, data: dict) -> "CoverageTable":
        table = cls()
        for item in (data or {}).get("topics", [])[:PLAN_TOPIC_MAX]:
            table.add(Topic(**item))
        return table


@dataclass
class Profile:
    """简历解析结果。让后续每一轮都能拿到"考什么、证据在哪"，而不是每次重读原文。"""

    target_role: str = "未指定岗位"
    years: str = "未知"
    skills: list = field(default_factory=list)
    projects: list = field(default_factory=list)
    highlights: list = field(default_factory=list)
    risks: list = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Profile":
        data = data or {}
        return cls(
            target_role=str(data.get("target_role") or "未指定岗位"),
            years=str(data.get("years") or "未知"),
            skills=[str(x) for x in data.get("skills") or []],
            projects=[str(x) for x in data.get("projects") or []],
            highlights=[str(x) for x in data.get("highlights") or []],
            risks=[str(x) for x in data.get("risks") or []],
            summary=str(data.get("summary") or ""),
        )

    def brief(self) -> str:
        lines = [
            f"目标岗位：{self.target_role}",
            f"经验年限：{self.years}",
            f"技能栈：{', '.join(self.skills) or '未识别'}",
            f"项目：{'; '.join(self.projects) or '未识别'}",
        ]
        if self.risks:
            lines.append(f"存疑点：{'; '.join(self.risks)}")
        return "\n".join(lines)


@dataclass
class RollingMemory:
    """滚动记忆：每轮把问答压成一句话，后续只注入摘要而非全量对话，控制上下文成本。"""

    notes: list = field(default_factory=list)

    def append(self, note: str) -> None:
        note = (note or "").strip()
        if note:
            self.notes.append(note)

    def digest(self) -> str:
        if not self.notes:
            return "（暂无历史表现记录）"
        text = "\n".join(f"- {n}" for n in self.notes)
        if len(text) > MEMORY_DIGEST_MAX_CHARS:
            text = text[-MEMORY_DIGEST_MAX_CHARS:]
        return text

    def to_dict(self) -> dict:
        return {"notes": self.notes}

    @classmethod
    def from_dict(cls, data: dict) -> "RollingMemory":
        return cls(notes=[str(x) for x in (data or {}).get("notes") or []])


@dataclass
class Turn:
    round_no: int
    topic_id: str
    topic_name: str
    question: str
    answer: str
    score: int
    is_followup: bool
    dimensions: dict = field(default_factory=dict)
    comment: str = ""
    suggestion: str = ""
    weakness: str = ""
    decision: str = ""      # 代码写回的决策说明，用于界面解释与日志审计

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Turn":
        return cls(**data)


@dataclass
class Session:
    """一次完整面试的状态。可序列化，因此支持中断后恢复，也方便离线评测。"""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    stage: str = "setup"
    resume: str = ""
    profile: Profile = field(default_factory=Profile)
    coverage: CoverageTable = field(default_factory=CoverageTable)
    memory: RollingMemory = field(default_factory=RollingMemory)
    turns: list = field(default_factory=list)
    round_no: int = 0
    pending_topic_id: str = ""
    pending_followup: bool = False
    current_question: str = ""
    summary: dict = field(default_factory=dict)
    injection_hits: int = 0
    fallbacks: list = field(default_factory=list)

    # ---------------------------------------------------------------- 统计
    def scores(self) -> list:
        return [t.score for t in self.turns]

    def average(self) -> float:
        values = self.scores()
        return round(sum(values) / len(values), 1) if values else 0.0

    def pending_topic(self):
        return self.coverage.get(self.pending_topic_id)

    # ---------------------------------------------------------------- 持久化
    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "stage": self.stage,
            "resume": self.resume,
            "profile": self.profile.to_dict(),
            "coverage": self.coverage.to_dict(),
            "memory": self.memory.to_dict(),
            "turns": [t.to_dict() for t in self.turns],
            "round_no": self.round_no,
            "pending_topic_id": self.pending_topic_id,
            "pending_followup": self.pending_followup,
            "current_question": self.current_question,
            "summary": self.summary,
            "injection_hits": self.injection_hits,
            "fallbacks": self.fallbacks,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        return cls(
            session_id=data.get("session_id") or uuid.uuid4().hex[:12],
            created_at=data.get("created_at") or "",
            stage=data.get("stage") or "setup",
            resume=data.get("resume") or "",
            profile=Profile.from_dict(data.get("profile") or {}),
            coverage=CoverageTable.from_dict(data.get("coverage") or {}),
            memory=RollingMemory.from_dict(data.get("memory") or {}),
            turns=[Turn.from_dict(t) for t in data.get("turns") or []],
            round_no=int(data.get("round_no") or 0),
            pending_topic_id=data.get("pending_topic_id") or "",
            pending_followup=bool(data.get("pending_followup")),
            current_question=data.get("current_question") or "",
            summary=data.get("summary") or {},
            injection_hits=int(data.get("injection_hits") or 0),
            fallbacks=list(data.get("fallbacks") or []),
        )

    def save(self, directory: Path = DATA_DIR) -> Path:
        path = Path(directory) / f"session_{self.session_id}.json"
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path
