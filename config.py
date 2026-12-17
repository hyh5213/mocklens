"""全局配置。

所有可调参数集中在此，报告中解释设计权衡时可以直接引用这些常量。
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
TRACE_DIR = DATA_DIR / "traces"
EVAL_DIR = ROOT / "eval"
ASSET_DIR = ROOT / "assets"

for _d in (DATA_DIR, TRACE_DIR, EVAL_DIR, ASSET_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env(name: str, default: str = "") -> str:
    """读取配置：优先环境变量 / .env，其次 Streamlit Cloud 的 secrets。"""
    value = (os.getenv(name) or "").strip()
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default


# ---------------------------------------------------------------- 模型接入
API_KEY = _env("OPENAI_API_KEY")
BASE_URL = _env("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
MODEL = _env("OPENAI_MODEL", "deepseek-chat")
REQUEST_TIMEOUT = 60

# 每个角色的采样参数：解析/评审要稳定，出题要一点多样性
ROLE_SETTINGS = {
    "parser": {"temperature": 0.1, "max_tokens": 900},
    "planner": {"temperature": 0.35, "max_tokens": 900},
    "interviewer": {"temperature": 0.7, "max_tokens": 220},
    "reviewer": {"temperature": 0.0, "max_tokens": 450},
    "summarizer": {"temperature": 0.2, "max_tokens": 900},
    "memory": {"temperature": 0.1, "max_tokens": 160},
}

# ---------------------------------------------------------------- 面试流程
MAX_ROUNDS = 4                 # 主问题轮数上限
MAX_FOLLOWUPS_PER_TOPIC = 1    # 每个考察点最多追问次数
FOLLOWUP_THRESHOLD = 65        # 得分低于该值才触发追问（控制流的分支条件）
PLAN_TOPIC_MIN = 5             # 规划者至少拆出的考察点数
PLAN_TOPIC_MAX = 6

# ---------------------------------------------------------------- 护栏阈值
MIN_ANSWER_LEN = 8
MIN_RESUME_LEN = 30
MAX_RESUME_CHARS = 6000
MAX_ANSWER_CHARS = 2000
SCORE_DIM_TOLERANCE = 15       # 总分与维度均值允许的最大偏差
DUPLICATE_RATIO = 0.85         # 问题文本相似度超过该值视为重复提问
CONTEXT_RESUME_CHARS = 1200    # 注入上下文时简历截断长度
MEMORY_DIGEST_MAX_CHARS = 600


def model_ready() -> bool:
    return bool(API_KEY) and API_KEY not in {"sk-your-key", "your-key", "sk-xxx"}
