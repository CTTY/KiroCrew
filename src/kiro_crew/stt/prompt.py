"""The text the local recogniser reads before each recording, and what guards it.

whisper.cpp conditions a decode on an *initial prompt*: text handed to the model as
if it had just been transcribed. The model continues in the same style, so a
sentence written the way a person speaks (Chinese with English terms left in
English, the names of their projects) is how one user tells a general model what
their dictation looks like. This module owns the three things that follow from it:
which stored value is usable (:func:`usable_prompt`), when a transcript may be
the prompt talking instead of the audio (:func:`echoes`), and the decode that
delivers such a transcript only when the audio itself bears it out
(:func:`decode`).

Pure text plus one coroutine over an engine it is handed: no numpy, no model, so
``config`` imports it to validate ``stt.initial_prompt`` without loading the
recogniser.
"""

from __future__ import annotations

import unicodedata
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from kiro_crew.stt.engine import WhisperEngine

#: Longest prompt stored, in characters. whisper.cpp keeps only the last half of the
#: model's text context (224 tokens for every catalog model), so a longer prompt
#: buys nothing: its head is the part the model never reads.
PROMPT_MAX_CHARS = 1000

#: A transcript is suspect when one unbroken run of the prompt makes up at least
#: this share of it. Measured with ``base`` on three seconds of room noise: the
#: model answered with the prompt's first forty characters, one of them changed (a
#: 73% run), and with its last three words (a 100% run). Half is below both, and a
#: sentence that only mentions a term from the prompt stays far under it.
_ECHO_SHARE = 0.5

#: How alike a suspect transcript and the decode without the prompt must be for the
#: suspect one to be kept, as :meth:`difflib.SequenceMatcher.ratio` over letters and
#: digits. Two decodes of the same speech differ in how terms are spelled (that is
#: what the prompt is for) and agree on the rest, which lands well above half; on
#: audio with no speech the second decode is empty or an unrelated filler, which
#: shares almost nothing with a copy of the prompt.
_AGREE_RATIO = 0.5

#: Unicode categories that cannot cross into the native library: control characters
#: (a NUL ends the C string the prompt travels in) and lone surrogates (they have no
#: UTF-8 encoding). Format characters stay: a zero-width joiner or non-joiner is
#: spelling in Persian, Hindi and other scripts.
_UNSENDABLE_CATEGORIES = frozenset({"Cc", "Cs"})


def usable_prompt(value: object) -> str | None:
    """The prompt *value* holds: ``""`` for none, ``None`` when it cannot be used.

    Whitespace runs, line breaks included, become one space: the prompt is a single
    passage to the model, and a settings field may hold several lines. Characters in
    :data:`_UNSENDABLE_CATEGORIES` are dropped instead of refusing the value, so text
    pasted with a stray control character is stored as what the person can see.
    Unusable is only a value that is not text, or one longer than
    :data:`PROMPT_MAX_CHARS` once folded.

    The one rule both writers apply: ``PUT /api/config/stt`` stores only what this
    returns and the config loader keeps only what this returns.
    """
    if not isinstance(value, str):
        return None
    spaced = " ".join(value.split())
    sendable = "".join(
        char for char in spaced if unicodedata.category(char) not in _UNSENDABLE_CATEGORIES
    )
    prompt = " ".join(sendable.split())
    return prompt if len(prompt) <= PROMPT_MAX_CHARS else None


def _letters(text: str) -> str:
    """*text* reduced to what was said: letters and digits, case folded."""
    return "".join(char for char in text.casefold() if char.isalnum())


def echoes(text: str, prompt: str) -> bool:
    """Whether *text* could be *prompt* repeated back instead of speech that was heard.

    A model given a prompt and audio with no speech in it tends to continue the
    prompt: it returns the prompt, a stretch of it, or a near copy. Such a
    transcript is mostly one unbroken run of the prompt, which is what this tests,
    on letters and digits only so punctuation the model added or dropped does not
    hide a copy.

    True is a suspicion, not a verdict: someone who says a phrase that is in their
    prompt produces the same text. :func:`decode` settles it against the audio.
    """
    spoken = _letters(text)
    hint = _letters(prompt)
    if not spoken or not hint:
        return False
    # The longest shared run is at most the whole prompt, so a transcript more than
    # 1 / _ECHO_SHARE times its length cannot reach the share. Answering here also
    # bounds the comparison below, which grows with both lengths.
    if len(spoken) * _ECHO_SHARE > len(hint):
        return False
    run = SequenceMatcher(None, hint, spoken, autojunk=False).find_longest_match(
        0, len(hint), 0, len(spoken)
    )
    return run.size >= len(spoken) * _ECHO_SHARE


def _agree(prompted: str, plain: str) -> bool:
    """Whether two decodes of one recording heard the same speech."""
    first = _letters(prompted)
    second = _letters(plain)
    if not first or not second:
        return False
    return SequenceMatcher(None, first, second, autojunk=False).ratio() >= _AGREE_RATIO


async def decode(engine: "WhisperEngine", pcm: "np.ndarray", prompt: str, **options: Any) -> str:
    """``engine.decode`` conditioned on *prompt*, never answering with the prompt alone.

    Decodes with the prompt. A transcript that :func:`echoes` it is checked against
    the audio: the recording is decoded once more without the prompt, and the
    prompted transcript is kept only when that second decode heard nearly the same
    thing. Otherwise the second decode is the answer.

    So a transcript that resembles the prompt is delivered only when a decode with
    nothing to copy bears it out. Someone who says a phrase from their own prompt
    keeps the spelling the prompt gave it, and a recording with no speech in it
    gets what it would have got with no prompt configured. The cost is a second
    decode, paid only for audio with no speech in it and for an utterance that is
    mostly a phrase from the prompt.

    *options* go to both decodes unchanged, so a superseding partial stays
    superseding and an ``expect`` refusal still answers ``""`` on the first. With
    no prompt this is ``engine.decode`` and nothing else.
    """
    if not prompt:
        return await engine.decode(pcm, **options)
    text = await engine.decode(pcm, prompt=prompt, **options)
    if not echoes(text, prompt):
        return text
    heard = await engine.decode(pcm, **options)
    return text if _agree(text, heard) else heard
