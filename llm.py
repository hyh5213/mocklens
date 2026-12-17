"""模型接入层：客户端、带重试的调用、JSON 强制解析。

所有 Agent 都只通过这里调模型，好处是重试、超时、降级、追踪只需实现一次。
"""

import json
import re
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from config import (
    BASE_URL,
    API_KEY,
    MODEL,
    REQUEST_TIMEOUT,
    ROLE_SETTINGS,
    model_ready,
)
from trace import Timer, Tracer

_TRANSIENT = (RateLimitError, APITimeoutError, APIConnectionError)
_MAX_TRIES = 2


class JSONParseError(Exception):
    """模型没有返回可解析的 JSON。raw 保留原文，便于界面上展示与排查。"""

    def __init__(self, message: str, raw: str = ""):
        super().__init__(message)
        self.raw = raw


def create_client():
    if not model_ready():
        return None
    return OpenAI(api_key=API_KEY, base_url=BASE_URL or "https://api.deepseek.com/v1")


def get_model() -> str:
    return MODEL or "deepseek-chat"


def describe_api_error(exc) -> str:
    if isinstance(exc, AuthenticationError):
        return "API Key 无效或已过期，请检查 .env 中的 OPENAI_API_KEY。"
    if isinstance(exc, PermissionDeniedError):
        return "当前 Key 没有该模型访问权限，请检查 OPENAI_MODEL 或账号权限。"
    if isinstance(exc, RateLimitError):
        return "请求过于频繁或额度不足（429），请稍后再试或检查账户余额。"
    if isinstance(exc, APITimeoutError):
        return "请求超时，请检查网络后重试。"
    if isinstance(exc, APIConnectionError):
        return "无法连接模型服务，请检查网络或 OPENAI_BASE_URL。"
    if isinstance(exc, BadRequestError):
        return f"请求参数被拒绝：{exc}"
    if getattr(exc, "status_code", None) == 402:
        return "账户余额不足，请先充值后再试。"
    return str(exc)


def chat(client, messages, role: str = "generic", tracer=None, json_mode: bool = False,
         temperature=None, max_tokens=None) -> str:
    """单次对话调用。瞬时错误自动重试，其余异常直接抛给上层做界面提示。"""
    settings = ROLE_SETTINGS.get(role, {})
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": settings.get("temperature", 0.5) if temperature is None else temperature,
        "max_tokens": settings.get("max_tokens", 600) if max_tokens is None else max_tokens,
        "timeout": REQUEST_TIMEOUT,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    tracer = tracer or Tracer()
    last_exc = None
    for attempt in range(1, _MAX_TRIES + 1):
        with Timer() as timer:
            try:
                response = client.chat.completions.create(**kwargs)
            except _TRANSIENT as exc:
                last_exc = exc
                tracer.log(role, get_model(), False, timer.elapsed_ms, attempt,
                           error=describe_api_error(exc))
                if attempt < _MAX_TRIES:
                    time.sleep(1.5 * attempt)
                    continue
                raise
            except BadRequestError as exc:
                # 部分兼容端点不支持 response_format，去掉后重试一次
                if json_mode and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                    tracer.log(role, get_model(), False, timer.elapsed_ms, attempt,
                               error="response_format 不被支持，已降级")
                    response = client.chat.completions.create(**kwargs)
                else:
                    tracer.log(role, get_model(), False, timer.elapsed_ms, attempt,
                               error=describe_api_error(exc))
                    raise
            except Exception as exc:
                tracer.log(role, get_model(), False, timer.elapsed_ms, attempt,
                           error=describe_api_error(exc))
                raise

        tracer.log(role, get_model(), True, timer.elapsed_ms, attempt,
                   usage=getattr(response, "usage", None))
        return (response.choices[0].message.content or "").strip()

    raise last_exc


def _strip_code_fence(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip()).strip()


def extract_json(text: str) -> dict:
    cleaned = _strip_code_fence(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise JSONParseError("输出中找不到 JSON 对象", raw=text)
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise JSONParseError(f"JSON 解析失败：{exc}", raw=text)
    if not isinstance(data, dict):
        raise JSONParseError("JSON 顶层不是对象", raw=text)
    return data


def chat_json(client, messages, role: str = "generic", tracer=None,
              validator=None, max_attempts: int = 3) -> dict:
    """要求模型输出 JSON。

    失败策略是「自修复」：把上一次的原文和错误原因回喂给模型，让它改正；
    连续失败才向上抛错。validator 可对字段做业务校验（比如分数字段）。
    """
    tracer = tracer or Tracer()
    attempt = 0
    last_error = None
    work_messages = list(messages)

    while attempt < max_attempts:
        attempt += 1
        raw = chat(client, work_messages, role=role, tracer=tracer, json_mode=True)
        try:
            data = extract_json(raw)
            if validator is not None:
                data = validator(data)
            return data
        except (JSONParseError, ValueError) as exc:
            last_error = exc
            raw_text = getattr(exc, "raw", raw)
            work_messages = list(messages) + [
                {"role": "assistant", "content": raw_text[:800]},
                {
                    "role": "user",
                    "content": (
                        f"上面的输出无法通过校验：{exc}。\n"
                        "请只输出一个合法的 JSON 对象，不要 Markdown 代码块、不要解释文字。"
                    ),
                },
            ]

    raise JSONParseError(
        f"连续 {max_attempts} 次未返回合法 JSON（{last_error}）",
        raw=getattr(last_error, "raw", ""),
    )
