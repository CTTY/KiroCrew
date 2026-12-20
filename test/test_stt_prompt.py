"""Tests for ``stt.initial_prompt``, the text the local model reads before a recording.

Four contracts, each with its own failure if broken:

* **One rule decides what is stored.** ``usable_prompt`` is what the PUT stores and
  what the loader keeps, so neither accepts a value the other drops.
* **The prompt belongs to one decode.** It is set on the shared native params for the
  call that asked for it and restored afterwards, so the next decode, from any
  session, runs with its own prompt or none.
* **The prompt alone is never delivered as a transcript.** A decode that answers
  with the prompt's own words is checked against a decode without it, and kept only
  when that one heard the same speech.
* **Every local decode carries it**: partial, phrase commit, final and batch.

No test loads a recogniser. Per-test config isolation comes from the autouse
``KIROCREW_HOME`` fixture in conftest.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aiohttp import web
from stt_engine_helpers import (  # noqa: F401 -- the fixture is requested by name
    _FakeBinding,
    _make_native,
    fake_engine_fixture,
)

import kiro_crew.dashboard.handlers.core as core
from kiro_crew.config.loader import config_path
from kiro_crew.config.section_builders import _build_stt_config
from kiro_crew.stt import engine as engine_mod
from kiro_crew.stt import models
from kiro_crew.stt import prompt as prompt_mod
from kiro_crew.stt import session as session_mod

SR = engine_mod.SAMPLE_RATE_HZ

#: A prompt written the way the setting is meant to be used: one language with the
#: terms of another left as they are spoken.
MIXED = "我们来看一下这个 PR，commit 之后 retry 失败了，snapshot 和 manifest 要 cleanup。"


def _tone(seconds: float = 1.0) -> np.ndarray:
    """Audible audio: the batch path skips the decode for digital silence."""
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


# ── the stored value ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", ""),
        ("   ", ""),
        (MIXED, MIXED),
        # A settings field may hold several lines; the model reads one passage.
        ("  Kiro Crew,\n iceberg-rust\t\tPR  ", "Kiro Crew, iceberg-rust PR"),
        # A NUL would end the C string the prompt travels in, and a lone surrogate
        # has no UTF-8 encoding: both are dropped, the text around them kept.
        ("commit\x00 retry\ud800", "commit retry"),
        # A zero-width non-joiner is spelling in Persian, so format characters stay.
        ("می\u200cخواهم", "می\u200cخواهم"),
        ("x" * prompt_mod.PROMPT_MAX_CHARS, "x" * prompt_mod.PROMPT_MAX_CHARS),
    ],
)
def test_usable_prompts_are_stored_as_one_passage(value: str, expected: str) -> None:
    assert prompt_mod.usable_prompt(value) == expected


@pytest.mark.parametrize(
    "value", ["x" * (prompt_mod.PROMPT_MAX_CHARS + 1), 5, None, ["commit"], {"a": 1}]
)
def test_unusable_prompts_are_refused(value: object) -> None:
    assert prompt_mod.usable_prompt(value) is None


def test_the_length_limit_counts_the_folded_text() -> None:
    """Padding a person cannot see must not make a prompt that fits unusable."""
    padded = "  " + ("ab " * 300) + "\n\n" * 200
    assert len(padded) > prompt_mod.PROMPT_MAX_CHARS
    assert prompt_mod.usable_prompt(padded) == ("ab " * 300).strip()


def test_defaults_to_no_prompt() -> None:
    assert _build_stt_config({}).initial_prompt == ""


def test_a_stored_prompt_is_loaded_folded() -> None:
    assert _build_stt_config({"initial_prompt": f"  {MIXED}\n"}).initial_prompt == MIXED


@pytest.mark.parametrize("stored", ["secret " * 200, 5, ["commit"]])
def test_an_unusable_stored_prompt_degrades_to_none_without_quoting_it(
    stored: object, caplog
) -> None:
    """The field holds free text a person wrote, so the notice names its shape only."""
    with caplog.at_level(logging.WARNING, logger="kiro_crew.config.loader"):
        cfg = _build_stt_config({"initial_prompt": stored})
    assert cfg.initial_prompt == ""
    notices = [r.getMessage() for r in caplog.records if "stt.initial_prompt" in r.getMessage()]
    assert len(notices) == 1
    assert "secret" not in notices[0] and "commit" not in notices[0]


# ── GET / PUT /api/config/stt ────────────────────────────────────────────


def _req(method: str = "GET", body: dict | None = None) -> Any:
    """A stub request from the local owner's own dashboard session."""
    req = MagicMock(spec=web.Request)
    req.method = method
    req.path = "/api/config/stt"
    claims = {"user": "local-app", "app": ""}
    req.get = lambda key, default=None: claims.get(key, default)
    req.__contains__.side_effect = lambda key: key in claims
    req.__getitem__.side_effect = claims.__getitem__
    req.app = {"state": SimpleNamespace(owner_id="")}
    if body is not None:
        req.json = AsyncMock(return_value=body)
    return req


def _stored_stt() -> dict:
    return json.loads(config_path().read_text(encoding="utf-8"))["stt"]


@pytest.fixture(name="settings_route")
def settings_route_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """``GET /api/config/stt`` probes the host; none of it is under test here."""
    monkeypatch.setattr(core, "_stt_prereq_commands", lambda provider: {})
    monkeypatch.setattr(core, "availability_detail", lambda stt: core.stt.Availability(False))


@pytest.mark.asyncio
async def test_put_then_get_round_trips_the_folded_prompt(settings_route) -> None:
    resp = await core.api_stt_config(_req("PUT", {"initial_prompt": f"{MIXED}\n\n"}))
    assert resp.status == 200
    assert json.loads(resp.body)["initial_prompt"] == MIXED
    assert _stored_stt()["initial_prompt"] == MIXED

    body = json.loads((await core.api_stt_config(_req("GET"))).body)
    assert body["initial_prompt"] == MIXED
    assert body["initial_prompt_max_chars"] == prompt_mod.PROMPT_MAX_CHARS


@pytest.mark.asyncio
async def test_an_empty_prompt_clears_it(settings_route) -> None:
    await core.api_stt_config(_req("PUT", {"initial_prompt": MIXED}))
    resp = await core.api_stt_config(_req("PUT", {"initial_prompt": ""}))
    assert json.loads(resp.body)["initial_prompt"] == ""
    assert _stored_stt()["initial_prompt"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("bogus", ["x" * (prompt_mod.PROMPT_MAX_CHARS + 1), 5, None, [MIXED]])
async def test_an_unusable_prompt_is_skipped_and_siblings_still_apply(
    bogus: object, settings_route
) -> None:
    """The PUT contract every field here follows: a malformed field is skipped, valid
    siblings land, and the stored prompt stays the one in force."""
    await core.api_stt_config(_req("PUT", {"initial_prompt": MIXED}))
    resp = await core.api_stt_config(
        _req("PUT", {"initial_prompt": bogus, "language_code": "fr-FR"})
    )
    assert resp.status == 200
    stored = _stored_stt()
    assert stored["initial_prompt"] == MIXED
    assert stored["language_code"] == "fr-FR"


# ── the prompt belongs to one decode ─────────────────────────────────────


class _PromptBinding(_FakeBinding):
    """Records the prompt each native decode ran with."""

    def __init__(self, raises: Exception | None = None, **kw) -> None:
        super().__init__(**kw)
        self.prompts: list[str] = []
        self._raises = raises

    def whisper_full(self, _ctx, params, _pcm, _n) -> int:
        self.prompts.append(params.initial_prompt)
        if self._raises is not None:
            raise self._raises
        return super().whisper_full(_ctx, params, _pcm, _n)


def _native_with_prompt(monkeypatch, fake, binding: _FakeBinding) -> None:
    monkeypatch.setattr(engine_mod, "_whisper_binding", lambda: binding)
    _make_native(monkeypatch, fake)
    fake._params = type("Params", (), {"audio_ctx": 0, "initial_prompt": ""})()


@pytest.mark.asyncio
async def test_a_prompt_conditions_its_own_decode_and_no_other(fake_engine, monkeypatch):
    """The params object is shared, so a decode with no prompt must not inherit one."""
    eng, fake = fake_engine
    await eng.ensure_loaded("base", "zh")
    binding = _PromptBinding()
    _native_with_prompt(monkeypatch, fake, binding)

    await eng.decode(_tone(), prompt=MIXED)
    await eng.decode(_tone())

    assert binding.prompts == [MIXED, ""]
    assert fake._params.initial_prompt == ""


@pytest.mark.asyncio
async def test_the_prompt_is_cleared_when_the_native_call_raises(fake_engine, monkeypatch):
    eng, fake = fake_engine
    await eng.ensure_loaded("base", "zh")
    _native_with_prompt(monkeypatch, fake, _PromptBinding(raises=RuntimeError("boom")))

    with pytest.raises(engine_mod.DecodeFailed):
        await eng.decode(_tone(), prompt=MIXED)
    assert fake._params.initial_prompt == ""


@pytest.mark.asyncio
async def test_a_prompt_and_a_sized_window_are_both_restored(fake_engine, monkeypatch):
    """A live partial sets both on the same call, and the final after it wants neither."""
    eng, fake = fake_engine
    await eng.ensure_loaded("base", "zh")
    binding = _PromptBinding()
    _native_with_prompt(monkeypatch, fake, binding)

    await eng.decode(_tone(2.0), superseding=True, sized_window=True, prompt=MIXED)

    assert binding.prompts == [MIXED]
    assert fake._params.initial_prompt == ""
    assert fake._params.audio_ctx == 0


@pytest.mark.asyncio
async def test_the_fallback_path_decodes_without_the_prompt(fake_engine, monkeypatch):
    """``Model.transcribe`` keeps any parameter it is given, so none is passed: a
    prompt handed to it would condition every later decode of the resident model."""
    eng, fake = fake_engine
    await eng.ensure_loaded("base", "zh")
    seen: list[dict] = []
    original = fake.transcribe

    def transcribe(pcm, abort_callback=None, **kw):
        seen.append(kw)
        return original(pcm, abort_callback=abort_callback, **kw)

    monkeypatch.setattr(fake, "transcribe", transcribe)
    assert await eng.decode(_tone(), prompt=MIXED) == "hello world"
    assert seen == [{}]


@pytest.mark.asyncio
async def test_a_binding_without_a_prompt_parameter_still_decodes(fake_engine, monkeypatch):
    eng, fake = fake_engine
    await eng.ensure_loaded("base", "zh")
    monkeypatch.setattr(engine_mod, "_whisper_binding", lambda: _FakeBinding())
    _make_native(monkeypatch, fake)
    assert not hasattr(fake._params, "initial_prompt")

    assert await eng.decode(_tone(), prompt=MIXED) == "hello world"
    assert not hasattr(fake._params, "initial_prompt")


# ── the prompt alone is never delivered as a transcript ──────────────────


@pytest.mark.parametrize(
    "transcript",
    [
        MIXED,
        # What `base` answered for three seconds of room noise under this prompt:
        # its first forty characters with one of them changed.
        "我们来看一下这个 PR，commit 之后 retrany 失败了。",
        # The prompt's tail, as a model continuing it produces.
        "manifest 要 cleanup",
        # Punctuation and case the model changed do not hide a copy.
        "我们来看一下这个pr COMMIT之后",
    ],
)
def test_a_transcript_that_is_mostly_one_run_of_the_prompt_is_suspect(transcript: str) -> None:
    assert prompt_mod.echoes(transcript, MIXED)


@pytest.mark.parametrize(
    "transcript",
    [
        "",
        "。，",
        "you",
        "www.fraud.com",
        # Speech that uses the prompt's terms is what the prompt is for.
        "帮我看一下 iceberg 的 commit 为什么会 retry 这么多次",
        "这个 snapshot 的 manifest 列表是空的，先别 cleanup",
    ],
)
def test_speech_that_only_shares_terms_with_the_prompt_is_not_suspect(transcript: str) -> None:
    assert not prompt_mod.echoes(transcript, MIXED)


def test_a_transcript_far_longer_than_the_prompt_is_never_compared() -> None:
    """A copy of the prompt cannot be most of a text over twice its length, and the
    comparison grows with both lengths, so a long recording is answered up front."""
    long_recording = (MIXED + " 然后我们再讨论别的事情，") * 40
    assert not prompt_mod.echoes(long_recording, MIXED)


class _ScriptedEngine:
    """Answers each decode from a script and records how it was asked."""

    def __init__(self, *texts: str) -> None:
        self._texts = list(texts)
        self.calls: list[dict] = []

    async def decode(self, pcm, **options) -> str:
        self.calls.append(options)
        return self._texts.pop(0)


@pytest.mark.asyncio
async def test_without_a_prompt_the_engine_is_asked_once_and_not_told_of_one() -> None:
    eng = _ScriptedEngine("spoken words")
    assert await prompt_mod.decode(eng, _tone(), "", kind="final") == "spoken words"
    assert eng.calls == [{"kind": "final"}]


@pytest.mark.asyncio
async def test_a_transcript_unlike_the_prompt_costs_one_decode() -> None:
    eng = _ScriptedEngine("帮我看一下这个 commit")
    text = await prompt_mod.decode(eng, _tone(), MIXED, expect="key", kind="final")
    assert text == "帮我看一下这个 commit"
    assert eng.calls == [{"prompt": MIXED, "expect": "key", "kind": "final"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("heard", ["", "you", "www.fraud.com"])
async def test_an_echo_the_audio_does_not_bear_out_is_replaced_by_the_plain_decode(
    heard: str,
) -> None:
    """A recording with no speech gets what it would have got with no prompt set:
    nothing, or the filler the session's own rules already handle. The second
    decode takes the first one's options, so a partial stays superseding."""
    eng = _ScriptedEngine("我们来看一下这个 PR，commit 之后 retrany 失败了。", heard)
    text = await prompt_mod.decode(
        eng, _tone(), MIXED, superseding=True, expect="key", kind="partial", sized_window=True
    )
    assert text == heard
    shared = {"superseding": True, "expect": "key", "kind": "partial", "sized_window": True}
    assert eng.calls == [{"prompt": MIXED, **shared}, shared]


@pytest.mark.asyncio
async def test_a_phrase_from_the_prompt_that_was_really_said_keeps_the_prompted_spelling() -> None:
    """Someone who says a phrase that is in their prompt is the case the prompt is
    for. The decode without it hears the same speech and spells the terms worse, so
    the two agree and the prompted transcript is the one delivered."""
    prompted = "commit 之后 retry 失败了"
    eng = _ScriptedEngine(prompted, "comit 之后瑞踹失败了")
    assert await prompt_mod.decode(eng, _tone(), MIXED, kind="final") == prompted
    assert len(eng.calls) == 2


@pytest.mark.asyncio
async def test_a_refused_decode_is_not_mistaken_for_an_echo() -> None:
    """``""`` is how the engine refuses a decode whose model was swapped; the caller's
    retry depends on seeing it after ONE decode."""
    eng = _ScriptedEngine("")
    assert await prompt_mod.decode(eng, _tone(), MIXED, expect="key") == ""
    assert len(eng.calls) == 1


# ── every local decode carries it ────────────────────────────────────────


class _RecordingEngine:
    """The engine surface a session uses, recording the prompt of every decode."""

    def __init__(self) -> None:
        self.loaded_key = engine_mod.LoadedKey("/stub/ggml-base.bin", "zh", 4)
        self.prompts: dict[str, set[str]] = {}

    def thread_count(self) -> int:
        return 4

    async def ensure_loaded(self, model_name: str, language: str, **_kw):
        return engine_mod.Availability(True)

    async def decode(self, pcm, *, kind: str, prompt: str = "", **_options) -> str:
        self.prompts.setdefault(kind, set()).add(prompt)
        return "帮我看一下这个 commit"

    async def maybe_evict(self) -> bool:
        return False


@pytest.fixture(name="recording")
def recording_fixture(monkeypatch, tmp_path) -> _RecordingEngine:
    """A recording engine behind the shared-engine seam, with the model on disk."""
    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    model = models.resolve(models.DEFAULT_MODEL)
    with (tmp_path / model.filename).open("wb") as weights:
        weights.truncate(model.size_bytes)
    eng = _RecordingEngine()
    monkeypatch.setattr(engine_mod, "shared_engine", lambda **_kw: eng)
    return eng


def _int16(pcm: np.ndarray) -> bytes:
    return (pcm * 32767).astype(np.int16).tobytes()


@pytest.mark.asyncio
async def test_a_live_session_gives_the_prompt_to_every_decode(recording) -> None:
    """Partial, phrase commit and final: text shown while speaking is spelled the way
    the final will be, and no decode kind is left out when one is added."""
    session = session_mod.LocalSession(
        language="zh", initial_prompt=MIXED, silence_ms=2000, partial_interval_ms=0
    )
    await session.prepare()
    quiet = _int16(np.full(int(SR * 0.5), 0.001, dtype=np.float32))
    speech = _int16(_tone(1.5))
    step = int(SR * 0.1) * 2
    for chunk in (quiet, speech, quiet, speech):
        for i in range(0, len(chunk), step):
            await session.feed(chunk[i : i + step])
    await session.finish()

    assert set(recording.prompts) == {"partial", "phrase_commit", "final"}
    assert all(prompts == {MIXED} for prompts in recording.prompts.values())


@pytest.mark.asyncio
async def test_the_batch_path_gives_the_prompt_to_its_decode(recording) -> None:
    text, availability = await session_mod.transcribe_pcm(
        _tone(), language="zh", initial_prompt=MIXED
    )
    assert availability.ok and text == "帮我看一下这个 commit"
    assert recording.prompts == {"batch": {MIXED}}
