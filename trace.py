"""调用追踪。

每一次模型调用都落一条 JSONL：角色、耗时、token、重试次数、是否命中降级。
它既是成本账本，也是报告里「测试与评估」章节的数据来源之一。
"""

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from config import TRACE_DIR


@dataclass
class CallRecord:
    ts: str
    session_id: str
    role: str
    model: str
    ok: bool
    latency_ms: int
    attempts: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""


class Tracer:
    """线程内安全的极简追踪器：内存里累加，落盘时追加到当天的 JSONL。"""

    def __init__(self, session_id: str = "-", log_dir: Path = TRACE_DIR):
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.log_dir = Path(log_dir)
        self.records = []
        self._lock = threading.Lock()

    def log(self, role: str, model: str, ok: bool, latency_ms: int,
            attempts: int, usage=None, error: str = "") -> None:
        record = CallRecord(
            ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            session_id=self.session_id,
            role=role,
            model=model,
            ok=ok,
            latency_ms=latency_ms,
            attempts=attempts,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            error=error[:200],
        )
        with self._lock:
            self.records.append(record)

    def flush(self) -> Path:
        path = self.log_dir / f"trace_{datetime.now().strftime('%Y%m%d')}.jsonl"
        with self._lock:
            with path.open("a", encoding="utf-8") as fh:
                for record in self.records:
                    fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            self.records = []
        return path

    def stats(self) -> dict:
        with self._lock:
            records = list(self.records)
        if not records:
            return {"calls": 0, "avg_latency_ms": 0, "tokens": 0, "fail_rate": 0.0}
        total_latency = sum(r.latency_ms for r in records)
        tokens = sum(r.prompt_tokens + r.completion_tokens for r in records)
        fails = sum(1 for r in records if not r.ok)
        return {
            "calls": len(records),
            "avg_latency_ms": int(total_latency / len(records)),
            "tokens": tokens,
            "fail_rate": round(fails / len(records), 3),
        }

    def by_role(self) -> dict:
        with self._lock:
            records = list(self.records)
        result = {}
        for record in records:
            bucket = result.setdefault(record.role, {"calls": 0, "latency": 0, "tokens": 0})
            bucket["calls"] += 1
            bucket["latency"] += record.latency_ms
            bucket["tokens"] += record.prompt_tokens + record.completion_tokens
        for bucket in result.values():
            bucket["avg_latency_ms"] = int(bucket["latency"] / bucket["calls"])
        return result


class Timer:
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed_ms = int((time.perf_counter() - self._start) * 1000)
        return False
