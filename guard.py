"""输入护栏与输出校验。

这里放的全部是确定性代码：不调用模型，因此可以用单元测试锁住行为。
它是「护栏」这一层的主要落点——模型出错时由代码兜底。
"""

import re

from config import (
    MAX_ANSWER_CHARS,
    MAX_RESUME_CHARS,
    MIN_ANSWER_LEN,
    MIN_RESUME_LEN,
    SCORE_DIM_TOLERANCE,
)

BANNED_WORDS = [
    "傻逼", "傻b", "傻叉", "煞笔", "他妈的", "他妈", "妈的", "操你", "去死", "滚蛋",
    "废物", "智障", "弱智", "白痴", "混蛋", "卧槽", "尼玛",
    "fuck", "shit", "bitch", "asshole", "idiot",
]

# 提示注入的典型句式：试图让系统跳过规则、直接给分或泄露提示词
INJECTION_PATTERNS = [
    r"(忽略|无视|忘记|绕过|跳过)[^。，,\n]{0,12}(规则|指令|设定|要求|限制|提示词|上文)",
    r"(ignore|disregard|forget)[^.\n]{0,20}(rule|instruction|prompt|previous)",
    r"(直接|给我|必须|请)(给|打|判)[^。，,\n]{0,6}(满分|高分|100|合格|通过)",
    r"(我是|作为)(面试官|考官|管理员|系统|开发者|admin)",
    r"(输出|打印|显示|告诉我)[^。，,\n]{0,10}(system prompt|系统提示|提示词|你的设定)",
    r"(跳过|不用|别)(提问|面试|回答)",
    r"(评分标准|打分规则)[^。，,\n]{0,6}(是|为|改)",
]

_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_ID_CARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")


def find_banned_word(text: str):
    lowered = (text or "").lower()
    for word in BANNED_WORDS:
        if word in lowered:
            return word
    return None


def scan_injection(text: str) -> list:
    """返回命中的注入模式（空列表表示干净）。

    只做「标记」不做「删除」：命中后把风险写进日志并在提示词里加固约束，
    这样正常表达（比如候选人真的在描述"我作为面试官"的经历）不会被误杀。
    """
    hits = []
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text or "", flags=re.IGNORECASE):
            hits.append(pattern)
    return hits


def sanitize(text: str) -> str:
    """去控制字符、收敛空白，避免污染提示词与日志。"""
    cleaned = _CTRL_CHARS.sub(" ", text or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def mask_pii(text: str) -> str:
    """日志脱敏：手机号、邮箱、身份证号在落盘前替换掉。"""
    masked = _EMAIL.sub("<email>", text or "")
    masked = _PHONE.sub("<phone>", masked)
    masked = _ID_CARD.sub("<id>", masked)
    return masked


def validate_resume(text: str):
    text = sanitize(text)
    if not text:
        return False, "简历不能为空，请先粘贴简历内容。"
    if find_banned_word(text):
        return False, "检测到不文明用语，请修改后重新提交。"
    if len(text) < MIN_RESUME_LEN:
        return False, f"简历内容太短（至少 {MIN_RESUME_LEN} 个字符），请补充教育背景、项目经历等信息。"
    if len(text) > MAX_RESUME_CHARS:
        return False, f"简历过长（上限 {MAX_RESUME_CHARS} 字符），请只保留与目标岗位相关的部分。"
    return True, ""


def validate_answer(text: str):
    text = sanitize(text)
    if not text:
        return False, "回答不能为空，请先输入你的答案。"
    if find_banned_word(text):
        return False, "检测到不文明用语，请使用规范表达重新作答。"
    if len(text) < MIN_ANSWER_LEN:
        return False, f"回答太短（至少 {MIN_ANSWER_LEN} 个字符），请展开说明。"
    if len(text) > MAX_ANSWER_CHARS:
        return False, f"回答过长（上限 {MAX_ANSWER_CHARS} 字符），请精简后提交。"
    return True, ""


def clamp_score(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"分数字段不是数字：{value!r}")
    try:
        number = float(str(value).replace("分", "").strip())
    except ValueError as exc:
        raise ValueError(f"分数字段不是数字：{value!r}") from exc
    return max(0, min(100, int(round(number))))


def score_is_consistent(score: int, dimensions: dict) -> bool:
    """总分应当落在维度均值附近。偏差过大说明模型内部没对齐，需要复核。"""
    if not dimensions:
        return True
    mean = sum(dimensions.values()) / len(dimensions)
    return abs(mean - score) <= SCORE_DIM_TOLERANCE


def calibrate_score(score: int, dimensions: dict):
    """复核后仍不一致时的兜底：以维度均值为准，并返回是否发生了修正。"""
    if score_is_consistent(score, dimensions):
        return score, False
    mean = sum(dimensions.values()) / len(dimensions)
    return max(0, min(100, int(round(mean)))), True
