"""Run-level reproducibility and measured transcript round-trip latency."""

import hashlib
import math
import os
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def suite_digest(qa_dir: Path, suite: str) -> str:
    digest = hashlib.sha256()
    paths = [*(qa_dir / "cases" / suite).glob("*.json"), *(qa_dir / "fixtures/smoke").glob("*.json")]
    for path in sorted(paths):
        digest.update(path.relative_to(qa_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def summarize(results, qa_dir: Path, suite: str, mode: str, execution_mode: str) -> dict:
    counts = Counter(result.status for result in results)
    latencies = sorted(
        reply.latency_ms for result in results if result.replay
        for reply in result.replay.replies if reply.latency_ms is not None
    )
    def percentile(fraction):
        return latencies[math.ceil(len(latencies) * fraction) - 1] if latencies else None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=qa_dir.parent,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "mode": mode,
        "execution_mode": execution_mode,
        "suite": suite,
        "recorded_at": datetime.now(UTC).isoformat(),
        "qa_base_revision": revision,
        "service_revision": os.getenv("QA_SERVICE_REVISION"),
        "provider": os.getenv("QA_PROVIDER"),
        "model": os.getenv("QA_MODEL"),
        "environment": os.getenv("QA_ENVIRONMENT"),
        "suite_sha256": suite_digest(qa_dir, suite),
        "counts": {status: counts[status] for status in ("passed", "failed", "blocked", "skipped")},
        "transcript_roundtrip_ms": {"samples": len(latencies), "p50": percentile(.50), "p95": percentile(.95)},
        "cases": [result.model_dump(mode="json") for result in results],
    }
