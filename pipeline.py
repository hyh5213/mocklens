"""控制流：把四个角色串成一条可解释的状态机。

面试官只负责「把考点问出来」，真正决定下一步做什么的是这里的确定性代码：
 记录得分 → 覆盖表更新 → 按策略挑选追问 / 下一考点 / 补强 / 结束
这样同一份简历 + 同一组分数，走出的流程是可复现的，也便于在报告里画流程图。
"""

from memory import Session, Topic
import config
from agents import (
    ask_question,
    compress_turn,
    parse_resume,
    plan_topics,
    review_answer,
    summarize_session,
)
from guard import scan_injection, validate_answer
from llm import describe_api_error
from trace import Tracer

DECISION_TEXT = {
    "followup": "得分低于 {threshold}，系统在「{topic}」上追加 1 次追问",
    "next": "「{topic}」考察完成，切换到未覆盖考点「{next_topic}」",
    "reinforce": "考察点已覆盖完毕但仍有轮次，回到最薄弱考点「{next_topic}」补强",
    "finish": "已达到轮次上限或考点全部覆盖，进入复盘",
    "fallback_followup": "追问生成失败，改为按模板追问",
}


class InterviewEngine:
    def __init__(self, client, tracer: Tracer = None):
        self.client = client
        self.tracer = tracer or Tracer()

    # ------------------------------------------------------------------ 开场
    def start(self, resume: str) -> Session:
        session = Session(resume=resume)
        self.tracer.session_id = session.session_id

        session.profile = parse_resume(self.client, resume, self.tracer)
        if any("兜底" in risk for risk in session.profile.risks):
            session.fallbacks.append("resume_parse_rule_based")

        session.coverage = plan_topics(self.client, session.profile, resume, self.tracer)
        if not session.coverage.topics:
            session.fallbacks.append("plan_empty")

        session.stage = "interview"
        session.round_no = 1
        topic = session.coverage.untouched()[0]
        session.pending_topic_id = topic.id
        session.pending_followup = False
        session.current_question = ask_question(self.client, session, topic, False, self.tracer)
        session.save()
        return session

    # ------------------------------------------------------------------ 一轮作答
    def submit(self, session: Session, answer: str) -> dict:
        ok, message = validate_answer(answer)
        if not ok:
            return {"ok": False, "error": message}

        topic = session.pending_topic()
        if topic is None:
            return {"ok": False, "error": "当前考点已失效，请重新开始面试。"}

        hits = scan_injection(answer)
        if hits:
            session.injection_hits += 1

        review = review_answer(
            self.client, session, topic, session.current_question, answer, self.tracer
        )

        session.coverage.record(topic.id, review["score"], session.pending_followup)
        if review["score"] < 60:
            topic.notes.append(review["weakness"] or review["comment"])

        note = compress_turn(
            self.client, topic, session.current_question, answer, review["score"], self.tracer
        )
        session.memory.append(note)

        decision, next_topic = self._decide(session, topic, review["score"])
        explain = self._explain(decision, topic, next_topic, review["score"])

        from memory import Turn  # 局部导入避免循环依赖

        turn = Turn(
            round_no=session.round_no,
            topic_id=topic.id,
            topic_name=topic.name,
            question=session.current_question,
            answer=answer,
            score=review["score"],
            is_followup=session.pending_followup,
            dimensions=review["dimensions"],
            comment=review["comment"],
            suggestion=review["suggestion"],
            weakness=review["weakness"],
            decision=explain,
        )
        session.turns.append(turn)

        result = {
            "ok": True,
            "review": review,
            "decision": decision,
            "explain": explain,
            "injection_hits": hits,
            "turn": turn,
        }

        if decision == "finish":
            session.stage = "review"
            result["summary"] = self.finish(session)
        else:
            session.current_question = self._ask(session, next_topic, decision == "followup")
            session.pending_topic_id = next_topic.id
            session.pending_followup = decision == "followup"
            if decision in ("next", "reinforce"):
                session.round_no += 1
            result["question"] = session.current_question

        session.save()
        return result

    # ------------------------------------------------------------------ 决策
    def _decide(self, session: Session, topic: Topic, score: int):
        if score < config.FOLLOWUP_THRESHOLD and session.coverage.can_followup(topic):
            return "followup", topic

        untouched = session.coverage.untouched()
        if untouched and session.round_no < config.MAX_ROUNDS:
            return "next", untouched[0]

        if session.round_no < config.MAX_ROUNDS:
            weakest = session.coverage.weakest()
            if weakest is not None and weakest.followup_count < config.MAX_FOLLOWUPS_PER_TOPIC:
                return "reinforce", weakest

        return "finish", None

    def _explain(self, decision: str, topic: Topic, next_topic, score: int) -> str:
        if decision == "finish":
            return DECISION_TEXT["finish"]
        if decision == "followup":
            return DECISION_TEXT["followup"].format(threshold=config.FOLLOWUP_THRESHOLD, topic=topic.name)
        key = "next" if decision == "next" else "reinforce"
        return DECISION_TEXT[key].format(topic=topic.name, next_topic=next_topic.name)

    def _ask(self, session: Session, topic: Topic, followup: bool) -> str:
        try:
            return ask_question(self.client, session, topic, followup, self.tracer)
        except Exception as exc:
            session.fallbacks.append(f"ask_question:{describe_api_error(exc)}")
            prefix = "你刚才的回答还不够具体，" if followup else ""
            return f"{prefix}请结合「{topic.name}」举一个具体例子，说明你的做法、取舍和结果。"

    # ------------------------------------------------------------------ 复盘
    def finish(self, session: Session) -> dict:
        try:
            summary = summarize_session(self.client, session, self.tracer)
        except Exception as exc:
            session.fallbacks.append(f"summary:{describe_api_error(exc)}")
            summary = self._rule_summary(session)
        session.summary = summary
        session.stage = "review"
        session.save()
        return summary

    def _rule_summary(self, session: Session) -> dict:
        """模型不可用时的兜底复盘：全部由覆盖表推导，保证界面不空。"""
        weak = [t for t in session.coverage.topics if t.weak]
        strong = [t for t in session.coverage.topics if t.asked_count > 0 and t.best_score >= 75]
        uncovered = [t.name for t in session.coverage.untouched()]
        average = session.average()
        verdict = "推荐" if average >= 80 else ("待定" if average >= 60 else "不推荐")
        next_steps = ["把本次低分考点各准备一个可量化的案例"]
        if uncovered:
            next_steps.append(f"下一场优先覆盖未考察的考点：{'、'.join(uncovered)}")
        return {
            "overall_score": int(round(average)),
            "verdict": verdict,
            "strengths": [f"{t.name}：最高 {t.best_score} 分" for t in strong] or ["暂无明显优势项"],
            "weaknesses": [f"{t.name}：最高 {t.best_score} 分" for t in weak] or ["暂无明显短板"],
            "suggestions": ["针对薄弱考点补充 STAR 结构的完整案例（背景-任务-行动-结果）"],
            "next_steps": next_steps,
            "comment": f"共完成 {len(session.turns)} 次作答，平均分 {average}。"
                       f"考察点覆盖率 {session.coverage.coverage_rate() * 100:.0f}%。",
        }
