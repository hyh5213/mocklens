"""Streamlit 界面：一次典型使用流程 = 粘贴简历 → 逐轮问答 → 复盘。

界面上刻意暴露「系统决策」与「考察点覆盖表」，让评分和提问逻辑可被观察，
这既是给候选人的解释，也是我们调试 Harness 的主要手段。
"""

from datetime import datetime

import json

import streamlit as st

import config
from agents import DIMENSION_LABELS
from llm import create_client, describe_api_error, get_model
from memory import Session, TOPIC_CATEGORIES
from pipeline import InterviewEngine
from trace import Tracer
from guard import mask_pii, scan_injection, validate_resume

st.set_page_config(page_title="模拟面试", layout="wide")

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 1060px; padding-top: 4.2rem; padding-bottom: 4rem;}
html, body, [class*="css"] {
  font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}
h1, h2, h3 {font-weight: 620; letter-spacing: -0.015em; color: #0B1220;}
p, li, .stMarkdown {color: #475569;}
hr {border-color: #EDF0F3;}

textarea {
  border-radius: 10px !important;
  border: 1px solid #E4E9EF !important;
  background: #FBFCFD !important;
  font-size: 14px !important;
  line-height: 1.75 !important;
  padding: 14px !important;
}
textarea:focus {
  border-color: #B6C2CF !important;
  box-shadow: 0 0 0 3px rgba(148, 163, 184, .12) !important;
}

.stButton > button {
  border-radius: 8px;
  border: 1px solid #0F172A;
  background: #0F172A;
  color: #FFFFFF;
  font-weight: 500;
  letter-spacing: .02em;
  padding: .5rem 1.5rem;
  transition: background .15s ease, border-color .15s ease;
}
.stButton > button:hover {background: #1E293B; border-color: #1E293B; color: #FFFFFF;}
.stButton > button:focus:not(:active) {border-color: #0F172A; color: #FFFFFF;}

section[data-testid="stSidebar"] {background: #FAFBFC; border-right: 1px solid #EDF0F3;}
section[data-testid="stSidebar"] h3 {
  font-size: 11px; letter-spacing: .14em; color: #8A97A6; font-weight: 600;
}
section[data-testid="stSidebar"] .stButton > button {
  background: transparent; color: #93A1B0; border: 1px solid transparent;
  padding: .35rem 0; font-size: 13px; font-weight: 400;
  display: flex; justify-content: flex-start;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: transparent; border-color: transparent; color: #0F172A;
}

div[data-testid="stExpander"] details {border: 1px solid #EDF0F3; border-radius: 10px;}
div[data-testid="stAlert"] {border-radius: 10px;}
</style>
""",
    unsafe_allow_html=True,
)

VERDICT_LABELS = {"pass": "通过", "borderline": "待定", "fail": "不通过"}


# ------------------------------------------------------------------ 初始化
def _client():
    if "client" not in st.session_state:
        st.session_state.client = create_client()
    return st.session_state.client


def _engine():
    client = _client()
    if client is None:
        return None
    if "tracer" not in st.session_state:
        st.session_state.tracer = Tracer()
    if "engine" not in st.session_state:
        st.session_state.engine = InterviewEngine(client, st.session_state.tracer)
    return st.session_state.engine


def _session() -> Session:
    if "session" not in st.session_state:
        st.session_state.session = Session()
    return st.session_state.session


def reset_all():
    for key in ("session", "engine", "tracer"):
        st.session_state.pop(key, None)


# ------------------------------------------------------------------ 侧栏
def render_sidebar():
    session = _session()
    with st.sidebar:
        st.subheader("运行状态")
        client = _client()
        if client is None:
            st.error("未检测到有效 API Key")
            st.caption("复制 .env.example 为 .env，填入真实 Key 后重启：")
            st.code("cp .env.example .env\n# 编辑 OPENAI_API_KEY", language="bash")
            st.stop()
        st.caption(f"当前模型 {get_model()}")

        st.divider()
        st.subheader("考察点覆盖")
        if session.coverage.topics:
            rate = session.coverage.coverage_rate()
            st.progress(rate, text=f"已覆盖 {len(session.coverage.covered())}/{len(session.coverage.topics)} 个考点")
            for topic in session.coverage.topics:
                icon = "○" if topic.asked_count == 0 else ("!" if topic.weak else "✓")
                st.caption(f"{icon} {topic.name} · {TOPIC_CATEGORIES.get(topic.category, topic.category)}")
        else:
            st.caption("尚未开始")

        st.divider()
        st.subheader("调用统计")
        stats = st.session_state.get("tracer").stats() if st.session_state.get("tracer") else {}
        if stats.get("calls"):
            st.caption(
                f"调用 {stats['calls']} 次 · 平均 {stats['avg_latency_ms']} ms · "
                f"tokens {stats['tokens']} · 失败率 {stats['fail_rate']}"
            )
        else:
            st.caption("暂无调用")

        st.divider()
        if st.button("重新开始", use_container_width=True):
            reset_all()
            st.rerun()
        st.caption(f"流程上限：{config.MAX_ROUNDS} 轮主问题 + 每考点最多 {config.MAX_FOLLOWUPS_PER_TOPIC} 次追问")


# ------------------------------------------------------------------ 首页
def render_setup():
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        st.markdown("## 模拟面试")
        st.markdown(
            '<p style="color:#6B7A8D;font-size:14.5px;line-height:1.9;margin:-0.6rem 0 1.6rem;">'
            "把简历拆成考察点，逐轮提问；回答含糊时自动追问，四轮后给出复盘。</p>",
            unsafe_allow_html=True,
        )
        resume = st.text_area(
            "简历内容",
            height=280,
            placeholder="粘贴简历：教育背景、项目经历（做了什么、用了什么、结果如何）、技能栈……",
        )
        _, btn = st.columns([5, 2])
        with btn:
            started = st.button("开始面试", type="primary", use_container_width=True)
        if started:
            ok, message = validate_resume(resume)
            if not ok:
                st.error(message)
                return
            engine = _engine()
            if engine is None:
                st.error("请先配置 OPENAI_API_KEY。")
                return
            with st.spinner("解析简历 → 拆解考察点 → 生成首个问题……"):
                try:
                    st.session_state.session = engine.start(mask_pii(resume).strip())
                except Exception as exc:
                    st.error(f"启动失败：{describe_api_error(exc)}")
                    return
            st.rerun()

        st.markdown('<div style="height:0.6rem"></div>', unsafe_allow_html=True)
        with st.expander("系统如何决定下一个问题"):
            st.markdown(
                "1. 简历先被解析成结构化画像与考察点清单，状态由代码维护；\n"
                "2. 出题受覆盖表约束，避免重复与偏题，覆盖率可量化；\n"
                "3. 追问由分数策略触发，不靠模型自觉；\n"
                "4. 评审官独立打分，总分与维度分不自洽会被强制复核；\n"
                "5. 每轮问答压缩成一句记忆，控制上下文成本。"
            )
        st.caption("演示提示：请勿粘贴真实姓名、手机号、身份证号等敏感信息。")


# ------------------------------------------------------------------ 面试中
def render_topic_panel(session: Session):
    topic = session.pending_topic()
    if topic is None:
        return
    kind = "追问" if session.pending_followup else "主问题"
    st.markdown(
        f"**当前考点**：{topic.name} ｜ {TOPIC_CATEGORIES.get(topic.category, topic.category)} ｜ "
        f"重要度 {topic.weight} ｜ 待答类型：{kind} ｜ 轮次 {session.round_no}/{config.MAX_ROUNDS}"
    )
    if topic.evidence:
        st.caption(f"简历线索：{topic.evidence}")


def render_transcript(session: Session):
    for turn in session.turns:
        with st.chat_message("assistant"):
            st.markdown(turn.question)
            st.caption(f"考点：{turn.topic_name}｜第 {turn.round_no} 轮" + ("｜追问" if turn.is_followup else ""))
        with st.chat_message("user"):
            st.markdown(turn.answer)
        st.caption(f"系统决策：{turn.decision}")


def render_review_card(review: dict):
    col1, col2 = st.columns([1, 3])
    with col1:
        st.metric("本题得分", f"{review['score']}")
        st.caption(f"结论：{VERDICT_LABELS.get(review['verdict'], review['verdict'] or '未评级')}")
        if review.get("calibrated"):
            st.caption("总分经一致性校正")
    with col2:
        if review.get("dimensions"):
            st.caption(" · ".join(
                f"{DIMENSION_LABELS.get(k, k)} {v}" for k, v in review["dimensions"].items()
            ))
        if review.get("comment"):
            st.markdown(f"**点评**：{review['comment']}")
        if review.get("weakness"):
            st.markdown(f"**薄弱点**：{review['weakness']}")
        if review.get("suggestion"):
            st.markdown(f"**建议**：{review['suggestion']}")


def render_interview():
    session = _session()
    st.markdown("## 模拟面试进行中")
    render_topic_panel(session)
    st.divider()
    render_transcript(session)

    with st.chat_message("assistant"):
        st.markdown(session.current_question)

    with st.form(key=f"answer_{len(session.turns)}"):
        answer = st.text_area(
            "你的回答",
            height=170,
            placeholder="建议用 STAR 结构：背景 → 任务 → 我的行动 → 量化结果；技术题请说出取舍理由。",
        )
        submitted = st.form_submit_button("提交回答", type="primary", use_container_width=True)

    if not submitted:
        return

    engine = _engine()
    with st.spinner("评审官评分 → 更新覆盖表 → 决策下一步……"):
        result = engine.submit(session, answer)

    if not result.get("ok"):
        st.error(result.get("error"))
        return

    st.session_state.last_result = result
    st.rerun()


# ------------------------------------------------------------------ 复盘
def build_markdown(session: Session) -> str:
    summary = session.summary or {}
    lines = [
        "# 模拟面试 · 面试复盘",
        "",
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- 会话：{session.session_id}",
        f"- 平均分：{session.average()}",
        f"- 考察点覆盖率：{session.coverage.coverage_rate() * 100:.0f}%",
        f"- 作答次数：{len(session.turns)}",
        "",
        f"## 综合结论：{summary.get('verdict', '-')}（{summary.get('overall_score', '-')} 分）",
        "",
        summary.get("comment", ""),
        "",
    ]
    for title, key in (("优势", "strengths"), ("待提升", "weaknesses"),
                       ("改进建议", "suggestions"), ("下一步动作", "next_steps")):
        if summary.get(key):
            lines += [f"### {title}", *[f"- {x}" for x in summary[key]], ""]
    lines += ["## 考察点覆盖", ""]
    for topic in session.coverage.topics:
        lines.append(
            f"- {topic.name}（重要度 {topic.weight}）：追问 {topic.followup_count} 次，"
            f"最高 {topic.best_score} 分{('，短板' if topic.weak else '')}"
        )
    uncovered = [t.name for t in session.coverage.untouched()]
    if uncovered:
        lines += ["", f"未覆盖考点（建议下一场优先）：{'、'.join(uncovered)}"]
    lines += ["", "## 逐题记录", ""]
    for idx, turn in enumerate(session.turns, 1):
        lines += [
            f"### {idx}. {turn.question}",
            f"- 考点：{turn.topic_name}（第 {turn.round_no} 轮{'，追问' if turn.is_followup else ''}）",
            f"- 回答：{turn.answer}",
            f"- 得分：{turn.score}",
            f"- 点评：{turn.comment}",
            f"- 建议：{turn.suggestion}",
            f"- 系统决策：{turn.decision}",
            "",
        ]
    return "\n".join(lines)


def render_review_page():
    session = _session()
    st.markdown("## 面试复盘")
    if not session.turns:
        st.info("暂无作答记录。")
        return

    summary = session.summary or {}
    cols = st.columns(4)
    cols[0].metric("平均分", session.average())
    cols[1].metric("综合评级", summary.get("verdict", "-"))
    cols[2].metric("作答次数", len(session.turns))
    cols[3].metric("覆盖率", f"{session.coverage.coverage_rate() * 100:.0f}%")

    st.subheader("综合点评")
    st.write(summary.get("comment", "（未生成）"))
    left, right = st.columns(2)
    with left:
        for title, key in (("优势", "strengths"), ("待提升", "weaknesses")):
            if summary.get(key):
                st.markdown(f"**{title}**")
                for item in summary[key]:
                    st.markdown(f"- {item}")
    with right:
        for title, key in (("改进建议", "suggestions"), ("下一步动作", "next_steps")):
            if summary.get(key):
                st.markdown(f"**{title}**")
                for item in summary[key]:
                    st.markdown(f"- {item}")

    st.subheader("考察点覆盖表")
    st.dataframe(
        [
            {
                "考察点": t.name,
                "类别": TOPIC_CATEGORIES.get(t.category, t.category),
                "重要度": t.weight,
                "主问题次数": t.asked_count,
                "追问次数": t.followup_count,
                "最高分": t.best_score,
                "短板": "是" if t.weak else "",
            }
            for t in session.coverage.topics
        ],
        use_container_width=True,
        hide_index=True,
    )

    uncovered = [t.name for t in session.coverage.untouched()]
    if uncovered:
        st.caption(f"本轮未覆盖考点（建议下一场优先考察）：{'、'.join(uncovered)}")

    st.subheader("逐题回顾")
    for idx, turn in enumerate(session.turns, 1):
        label = f"{idx}. {turn.topic_name} · {turn.score} 分 · {turn.question[:26]}"
        with st.expander(label):
            st.markdown(f"**问题**：{turn.question}")
            st.markdown(f"**回答**：{turn.answer}")
            st.markdown(f"**点评**：{turn.comment}")
            st.markdown(f"**建议**：{turn.suggestion}")
            st.caption(f"系统决策：{turn.decision}")

    if session.injection_hits:
        st.warning(f"检测到 {session.injection_hits} 处疑似提示注入，已按普通文本处理并记录。")

    st.download_button(
        "下载复盘（Markdown）",
        data=build_markdown(session),
        file_name=f"面试复盘_{session.session_id}.md",
        mime="text/markdown",
    )
    st.download_button(
        "下载会话状态（JSON）",
        data=json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
        file_name=f"session_{session.session_id}.json",
        mime="application/json",
    )


def main():
    render_sidebar()
    session = _session()
    if session.stage == "setup":
        render_setup()
    elif session.stage == "interview":
        render_interview()
    else:
        render_review_page()


main()
