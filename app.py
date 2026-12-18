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
from memory import Session, TOPIC_CATEGORIES, grade_for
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

.stButton > button, .stFormSubmitButton > button,
button[data-testid^="stBaseButton"], button[kind="primary"], button[kind="secondary"] {
  border-radius: 8px;
  border: 1px solid #14181F !important;
  background: #14181F !important;
  color: #FFFFFF !important;
  font-weight: 500;
  letter-spacing: .02em;
  padding: .5rem 1.5rem;
  transition: background .15s ease, border-color .15s ease;
}
.stButton > button p, .stFormSubmitButton > button p,
button[data-testid^="stBaseButton"] p, button[kind="primary"] p, button[kind="secondary"] p {
  color: #FFFFFF !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover,
button[data-testid^="stBaseButton"]:hover {
  background: #232B36 !important; border-color: #232B36 !important; color: #FFFFFF !important;
}
.stButton > button:focus:not(:active), .stFormSubmitButton > button:focus:not(:active) {
  border-color: #14181F !important; color: #FFFFFF !important;
}

section[data-testid="stSidebar"] {background: #FAFBFC; border-right: 1px solid #EDF0F3;}
section[data-testid="stSidebar"] h3 {
  font-size: 11px; letter-spacing: .14em; color: #8A97A6; font-weight: 600;
}
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] {
  background: #FFFFFF !important; border: 1px solid #D7DEE7 !important;
  color: #0F172A !important; font-size: 13px; font-weight: 500;
  padding: .45rem .9rem;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] p {
  color: #0F172A !important;
}
section[data-testid="stSidebar"] .stButton > button:hover,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"]:hover {
  background: #F4F6F8 !important; border-color: #B9C4D0 !important;
}

div[data-testid="stProgress"] div[role="progressbar"] div {background-color: #2F6FEB !important;}
div[data-testid="stProgress"] > div > div > div {background-color: #2F6FEB !important;}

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
            st.error("模型未就绪：未检测到有效 API Key")
            st.caption("在服务端配置 OPENAI_API_KEY 后点击下方「重新检测」。")
            st.session_state.no_key = True
            return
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
        with st.expander("调用统计（调试）"):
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
SAMPLE_RESUME = """张明｜后端开发工程师｜5 年经验

【教育背景】
2015.09-2019.06 华东理工大学 计算机科学与技术 本科

【技能栈】
Python、Go、MySQL、Redis、Kafka、Kubernetes、Docker；熟悉高并发读写与分布式限流

【项目经历】
1. 订单中心重构（2023，负责人）
   背景：日订单 200 万，旧单体库写入瓶颈，接口超时率 3%。
   做法：订单主从表拆分 + 按 user_id 分库分表，引入 Kafka 异步落库，Redis 缓存热点订单。
   结果：P99 从 1.8s 降到 220ms，超时率降到 0.05%，大促零故障。
2. 支付对账平台（2022，核心开发）
   做法：T+1 对账任务用 Go 重写，双路校验（支付流水 vs 账务流水），差异自动进人工工单。
   结果：对账耗时从 4 小时降到 25 分钟，资金差异发现时效由天级提升到小时级。

【协作与成长】
带过 3 人小组做需求拆解与 Code Review；近一年在读《数据密集型应用系统设计》，做过团队内 Kafka 分享。
"""

STEPS = (
    ("01", "准备简历", "粘贴简历，或直接点「使用示例简历」一键开始"),
    ("02", "回答问题", f"{config.MAX_ROUNDS} 轮主问题，回答含糊会自动追问"),
    ("03", "查看复盘", "评分、短板与下一步动作，可下载留存"),
)


def _fill_sample():
    st.session_state.resume_input = SAMPLE_RESUME
    st.session_state.autostart = True


def _start_interview(resume_text: str) -> None:
    ok, message = validate_resume(resume_text)
    if not ok:
        st.error(message)
        return
    engine = _engine()
    if engine is None:
        st.error("模型未就绪，请检查网络或配置后重试。")
        return
    try:
        with st.spinner("解析简历 → 拆解考察点 → 生成首个问题……"):
            st.session_state.session = engine.start(mask_pii(resume_text).strip())
    except Exception as exc:
        st.error(f"启动失败：{describe_api_error(exc)}")
        st.caption("可稍后再次点击「开始面试」重试，已填写的简历不会丢失。")
        return
    st.rerun()


def render_setup():
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        st.markdown("## 模拟面试")
        st.markdown(
            '<p style="color:#6B7A8D;font-size:14.5px;line-height:1.9;margin:-0.6rem 0 1.4rem;">'
            "把简历拆成考察点，逐轮提问；回答含糊时自动追问，四轮后给出复盘。</p>",
            unsafe_allow_html=True,
        )

        step_cols = st.columns(3)
        for col, (no, title, desc) in zip(step_cols, STEPS):
            col.markdown(
                '<div style="border-top:2px solid #14181F;padding-top:.6rem;">'
                f'<div style="font-size:11px;letter-spacing:.12em;color:#9AA7B6;">{no}</div>'
                f'<div style="font-size:13.5px;font-weight:600;color:#111827;margin:.2rem 0 .2rem;">{title}</div>'
                f'<div style="font-size:12.5px;color:#7B8794;line-height:1.7;">{desc}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div style="height:1.2rem"></div>', unsafe_allow_html=True)
        resume = st.text_area(
            "简历内容",
            key="resume_input",
            height=240,
            placeholder="粘贴简历：教育背景、项目经历（做了什么、用了什么、结果如何）、技能栈……",
        )

        c1, c2 = st.columns([1, 1])
        with c1:
            st.button("使用示例简历一键开始", on_click=_fill_sample, use_container_width=True)
        with c2:
            started = st.button("开始面试", type="primary", use_container_width=True)

        autostart = st.session_state.pop("autostart", False)
        if started or autostart:
            _start_interview(resume)

        st.markdown('<div style="height:0.4rem"></div>', unsafe_allow_html=True)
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


def render_last_feedback(session: Session):
    """答完一题立刻给出分数与点评，不用等到最后复盘。"""
    if not session.turns:
        return
    turn = session.turns[-1]
    review = (st.session_state.get("last_result") or {}).get("review") or {}
    if review.get("score") != turn.score:
        review = {
            "score": turn.score,
            "verdict": "pass" if turn.score >= 75 else ("borderline" if turn.score >= 60 else "fail"),
            "dimensions": turn.dimensions,
            "comment": turn.comment,
            "weakness": turn.weakness,
            "suggestion": turn.suggestion,
            "calibrated": False,
        }
    st.markdown("#### 上一题反馈")
    render_review_card(review)


def render_interview():
    session = _session()
    st.markdown("## 模拟面试进行中")
    render_topic_panel(session)
    st.divider()
    render_transcript(session)
    render_last_feedback(session)

    with st.chat_message("assistant"):
        st.markdown(session.current_question)

    with st.form(key=f"answer_{len(session.turns)}"):
        answer = st.text_area(
            "你的回答",
            height=170,
            placeholder="建议用 STAR 结构：背景 → 任务 → 我的行动 → 量化结果；技术题请说出取舍理由。",
        )
        submitted = st.form_submit_button("提交回答", type="primary", use_container_width=True)

    end_col, tip_col = st.columns([1, 3])
    with end_col:
        end_now = st.button("结束面试，看复盘", use_container_width=True)
    with tip_col:
        st.caption(
            f"答满 {config.MAX_ROUNDS} 轮会自动进入复盘；也可以随时提前结束。"
        )
    if end_now:
        engine = _engine()
        if engine is None:
            st.error("模型未就绪，请稍后重试。")
        elif not session.turns:
            st.error("还没有作答记录，先回答至少一题再结束。")
        else:
            try:
                with st.spinner("正在生成复盘……"):
                    engine.finish(session)
            except Exception as exc:
                st.error(f"复盘生成失败：{describe_api_error(exc)}")
            else:
                st.rerun()

    pending = st.session_state.get("pending_answer")
    if not submitted and pending:
        if st.button("重试上一次提交", type="primary"):
            answer = pending
            submitted = True

    if not submitted:
        return

    engine = _engine()
    if engine is None:
        st.session_state.pending_answer = answer
        st.error("模型未就绪，请检查网络或配置后重试。")
        return

    try:
        with st.spinner("评审官评分 → 更新覆盖表 → 决策下一步……"):
            result = engine.submit(session, answer)
    except Exception as exc:
        st.session_state.pending_answer = answer
        st.error(f"本轮处理失败：{describe_api_error(exc)}")
        st.caption("回答已保留，点「重试上一次提交」不必重新输入。")
        return

    if not result.get("ok"):
        st.session_state.pending_answer = answer
        st.error(result.get("error") or "本轮处理失败，请重试。")
        st.caption("回答已保留，点「重试上一次提交」不必重新输入。")
        return

    st.session_state.pop("pending_answer", None)
    st.session_state.last_result = result
    st.rerun()


# ------------------------------------------------------------------ 复盘
def _merge_actions(summary: dict) -> list:
    """把「改进建议」与「下一步动作」合并去重，避免复盘页出现两段重复内容。"""
    items = list(summary.get("suggestions") or []) + list(summary.get("next_steps") or [])
    seen, merged = set(), []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            merged.append(text)
    return merged


def _clean_comment(session: Session, summary: dict, verdict: str) -> str:
    """总评兜底：模型可能写「待定」或干脆没写，统一换成按分数算出的评级。"""
    comment = str(summary.get("comment") or "").strip()
    if not comment:
        return (
            f"共作答 {len(session.turns)} 次，平均 {session.average()} 分，"
            f"覆盖 {len(session.coverage.covered())}/{len(session.coverage.topics)} 个考察点。"
        )
    return comment.replace("待定", verdict)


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
        f"## 综合结论：{grade_for(session.average())}（{session.average()} 分）",
        "",
        summary.get("comment", ""),
        "",
    ]
    for title, items in (
        ("优势", summary.get("strengths") or []),
        ("主要短板", summary.get("weaknesses") or []),
        ("下一步可执行动作", _merge_actions(summary)),
    ):
        if items:
            lines += [f"### {title}", *[f"- {x}" for x in items], ""]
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
    verdict = grade_for(session.average())
    average = session.average()
    covered = len(session.coverage.covered())
    total = len(session.coverage.topics)

    st.markdown(
        '<p style="font-size:15px;color:#334155;line-height:1.9;margin:-.3rem 0 1rem;">'
        f"整体结论：<b>{verdict}</b>　平均 {average} 分　作答 {len(session.turns)} 次　"
        f"覆盖 {covered}/{total} 个考察点</p>",
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    cols[0].metric("平均分", average)
    cols[1].metric("综合评级", verdict)
    cols[2].metric("考察点覆盖率", f"{session.coverage.coverage_rate() * 100:.0f}%")

    st.markdown("#### 综合点评")
    st.write(_clean_comment(session, summary, verdict))

    s_col, w_col, a_col = st.columns(3)
    for col, title, items in (
        (s_col, "优势", summary.get("strengths") or []),
        (w_col, "主要短板", summary.get("weaknesses") or []),
        (a_col, "下一步可执行动作", _merge_actions(summary)),
    ):
        with col:
            st.markdown(f"**{title}**")
            if items:
                for item in items[:4]:
                    st.markdown(f"- {item}")
            else:
                st.caption("暂无")

    st.markdown("#### 考察点覆盖表")
    st.dataframe(
        [
            {
                "考察点": t.name,
                "维度": TOPIC_CATEGORIES.get(t.category, t.category),
                "主问题数": t.asked_count,
                "追问数": t.followup_count,
                "是否薄弱": "-" if t.asked_count == 0 else ("是" if t.weak else "否"),
                "得分": "-" if t.asked_count == 0 else str(t.best_score),
            }
            for t in session.coverage.topics
        ],
        use_container_width=True,
        hide_index=True,
    )

    uncovered = [t.name for t in session.coverage.untouched()]
    if uncovered:
        st.caption(f"未考察考点（建议下一场优先）：{'、'.join(uncovered)}")

    st.markdown("#### 逐题回顾")
    default_idx = max(range(len(session.turns)), key=lambda i: session.turns[i].score) + 1
    for idx, turn in enumerate(session.turns, 1):
        with st.expander(
            f"第 {idx} 题 · {turn.topic_name} · {turn.score} 分",
            expanded=(idx == default_idx),
        ):
            st.markdown(f"**问题**：{turn.question}")
            st.markdown(f"**回答**：{turn.answer}")
            if turn.comment:
                st.markdown(f"**点评**：{turn.comment}")
            if turn.suggestion:
                st.markdown(f"**建议**：{turn.suggestion}")
            st.caption(
                f"第 {turn.round_no} 轮{'（追问）' if turn.is_followup else '（主问题）'}"
                f"　系统决策：{turn.decision}"
            )

    if session.injection_hits:
        st.warning(f"检测到 {session.injection_hits} 处疑似提示注入，已按普通文本处理并记录。")

    act_left, act_right = st.columns([1, 1])
    with act_left:
        st.download_button(
            "下载复盘（Markdown）",
            data=build_markdown(session),
            file_name=f"面试复盘_{session.session_id}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with act_right:
        if st.button("重新开始 / 换简历再面", type="primary", use_container_width=True):
            reset_all()
            st.rerun()

    with st.expander("调试信息"):
        st.caption(f"会话 {session.session_id}　阶段 {session.stage}")
        if session.fallbacks:
            st.caption("兜底记录：" + "；".join(session.fallbacks[:4]))
        st.download_button(
            "下载会话状态（JSON）",
            data=json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
            file_name=f"session_{session.session_id}.json",
            mime="application/json",
        )


def main():
    render_sidebar()
    if st.session_state.get("no_key"):
        _, mid, _ = st.columns([1, 6, 1])
        with mid:
            st.markdown("## 模拟面试")
            st.error("应用暂不可用：服务端未配置模型密钥。")
            st.markdown("配置完成后点击下方按钮重新检测，已填写的简历不会丢失。")
            if st.button("重新检测", type="primary"):
                st.session_state.pop("client", None)
                st.session_state.pop("no_key", None)
                st.rerun()
        return

    session = _session()
    if session.stage == "setup":
        render_setup()
    elif session.stage == "interview":
        render_interview()
    else:
        render_review_page()


main()
