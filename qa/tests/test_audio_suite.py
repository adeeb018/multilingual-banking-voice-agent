import io
from pathlib import Path
import wave
from zipfile import ZipFile

import pytest

from qa.runner.audio import AudioCase, check_concepts, excerpt_wav, load_audio_cases, prepare_audio


def test_manifest_covers_all_three_organizer_recordings():
    path = Path(__file__).resolve().parents[1] / "fixtures/audio/au-examples.json"
    cases = load_audio_cases(path)
    assert {case.source.rsplit("/", 1)[-1] for case in cases} == {
        "Rec1.m4a", "Rec2_Eng.m4a", "Rec3_Eng_Hin.m4a",
    }


def test_audio_concepts_require_each_meaning():
    concepts = {"card": ["debit card", "डेबिट कार्ड"], "negation": ["do not", "मत"]}
    assert check_concepts("Please do not block my debit card.", concepts) == {"card": True, "negation": True}
    assert check_concepts("डेबिट कार्ड ब्लॉक मत करना।", concepts) == {"card": True, "negation": True}
    assert check_concepts("Block the debit card.", concepts) == {"card": True, "negation": False}


def test_excerpt_is_16k_mono_and_enforces_recording_boundary():
    case = AudioCase(case_id="AUD-TEST-01", source="Usecase 3_BharatVoice/Recordings/Rec1.m4a",
                     source_sha256="0" * 64, start_ms=1000, end_ms=2000,
                     scenario="Test audio crop", expected_concepts={"balance": ["balance"]})
    pcm = b"\x00\x00" * 48000
    with wave.open(io.BytesIO(excerpt_wav(pcm, case)), "rb") as audio:
        assert audio.getframerate() == 16000
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getnframes() == 16000
    with pytest.raises(ValueError, match="exceeds recording duration"):
        excerpt_wav(b"", case)


def test_changed_source_recording_is_refused_before_audio_decode(tmp_path):
    case = AudioCase(case_id="AUD-TEST-01", source="Usecase 3_BharatVoice/Recordings/Rec1.m4a",
                     source_sha256="0" * 64, start_ms=0, end_ms=1000,
                     scenario="Test recording digest", expected_concepts={"balance": ["balance"]})
    archive = tmp_path / "changed.zip"
    with ZipFile(archive, "w") as source:
        source.writestr(case.source, b"changed source")
    with pytest.raises(ValueError, match="recording digest differs"):
        prepare_audio(archive, [case])
