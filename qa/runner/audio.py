"""Replay selected organizer audio excerpts through the Voice speech proxy."""

import argparse
import hashlib
import io
import json
import re
import time
import unicodedata
import wave
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

SAMPLE_RATE = 16000
KEYTERMS = ("EMI", "FD", "debit card", "block", "T-PIN", "balance", "statement", "AU Bank")
MODEL = "saaras:v4"


class AudioCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1)
    source: str = Field(pattern=r"^Usecase 3_BharatVoice/Recordings/[^/]+\.m4a$")
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    scenario: str = Field(min_length=1)
    expected_concepts: dict[str, list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_excerpt(self):
        if not 0 < self.end_ms - self.start_ms <= 30000:
            raise ValueError("Audio excerpts must be longer than zero and at most 30 seconds.")
        if any(not name.strip() or not aliases or any(not alias.strip() for alias in aliases)
               for name, aliases in self.expected_concepts.items()):
            raise ValueError("Each concept requires at least one nonblank expected phrase.")
        return self


def load_audio_cases(path: Path) -> list[AudioCase]:
    cases = [AudioCase.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Audio case IDs must be unique and the suite must be nonempty.")
    return cases


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(char).startswith(("P", "S")) else char for char in text)
    return " ".join(text.split())


def check_concepts(transcript: str, concepts: dict[str, list[str]]) -> dict[str, bool]:
    normalized = " " + normalize_text(transcript) + " "
    return {name: any(" " + normalize_text(alias) + " " in normalized for alias in aliases)
            for name, aliases in concepts.items()}


def decode_pcm(raw: bytes) -> bytes:
    # Optional audio dependency; case validation and text replay do not import PyAV.
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    frames = []
    with av.open(io.BytesIO(raw)) as container:
        for frame in container.decode(audio=0):
            frames.extend(output.to_ndarray().tobytes() for output in resampler.resample(frame))
        frames.extend(output.to_ndarray().tobytes() for output in resampler.resample(None))
    return b"".join(frames)


def excerpt_wav(pcm: bytes, case: AudioCase) -> bytes:
    first = case.start_ms * SAMPLE_RATE // 1000 * 2
    last = case.end_ms * SAMPLE_RATE // 1000 * 2
    if last > len(pcm):
        raise ValueError(f"{case.case_id}: excerpt exceeds recording duration.")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm[first:last])
    return output.getvalue()


def prepare_audio(archive: Path, cases: list[AudioCase]) -> dict[str, bytes]:
    decoded = {}
    digests = {}
    with ZipFile(archive) as source:
        for case in cases:
            if case.source not in decoded:
                raw = source.read(case.source)
                digests[case.source] = hashlib.sha256(raw).hexdigest()
                if digests[case.source] != case.source_sha256:
                    raise ValueError(f"{case.case_id}: recording digest differs from the reviewed source.")
                decoded[case.source] = decode_pcm(raw)
            if digests[case.source] != case.source_sha256:
                raise ValueError(f"{case.case_id}: recording digest mismatch.")
    return {case.case_id: excerpt_wav(decoded[case.source], case) for case in cases}


def run_audio_suite(cases: list[AudioCase], clips: dict[str, bytes], proxy_url: str) -> dict:
    url = urlsplit(proxy_url)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost")
            or url.username or url.query or url.fragment or url.path not in ("", "/")):
        raise ValueError("Use the local Voice Vite proxy base URL.")
    results = []
    with httpx.Client(base_url=proxy_url, timeout=45, trust_env=False) as client:
        for case in cases:
            result = {"case_id": case.case_id, "source": case.source, "source_sha256": case.source_sha256,
                      "start_ms": case.start_ms, "end_ms": case.end_ms,
                      "scenario": case.scenario, "expected_concepts": case.expected_concepts,
                      "clip_sha256": hashlib.sha256(clips[case.case_id]).hexdigest()}
            started = time.perf_counter()
            try:
                response = client.post("/api/sarvam/speech-to-text",
                                       files={"file": ("turn.wav", clips[case.case_id], "audio/wav")},
                                       data={"model": MODEL, "mode": "codemix", "keyterms": json.dumps(KEYTERMS)})
                result["http_status"] = response.status_code
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("Invalid speech response.")
                transcript = body.get("transcript")
                if not isinstance(transcript, str) or not transcript.strip():
                    raise ValueError("Empty or invalid speech transcript.")
                checks = check_concepts(transcript, case.expected_concepts)
                result.update(status="passed" if all(checks.values()) else "failed", concept_checks=checks,
                              detected_language=body.get("language_code"),
                              language_probability=body.get("language_probability"),
                              transcript=re.sub(r"(?:\d[\s.,-]*){4,}", "[REDACTED]", transcript))
            except (httpx.HTTPError, ValueError) as error:
                result.update(status="blocked", error=type(error).__name__)
            result["request_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            results.append(result)
    counts = Counter(result["status"] for result in results)
    return {"mode": "organizer_audio_concept_replay", "recorded_at": datetime.now(UTC).isoformat(),
            "model": MODEL, "speech_mode": "codemix", "sample_rate": SAMPLE_RATE,
            "keyterms": list(KEYTERMS), "reference": "provisional concept labels; no human-verified word transcript",
            "counts": {status: counts[status] for status in ("passed", "failed", "blocked")}, "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "fixtures/audio/au-examples.json")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--proxy-url", help="Local Voice Vite URL; omit to validate and prepare clips only.")
    args = parser.parse_args()
    cases = load_audio_cases(args.manifest)
    clips = prepare_audio(args.archive, cases)
    report = run_audio_suite(cases, clips, args.proxy_url) if args.proxy_url else {"status": "validated", "count": len(clips)}
    report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report.get("counts", {}).get("failed") else 2 if report.get("counts", {}).get("blocked") else 0


if __name__ == "__main__":
    raise SystemExit(main())
