import os

import pytest

os.environ.setdefault("MINDEASE_EMBEDDER", "tfidf")  # fast, no downloads
os.environ["MINDEASE_LLM"] = "off"

from mindease.config import get_settings  # noqa: E402
from mindease.knowledge import load_intents  # noqa: E402
from mindease.responder import MindEase  # noqa: E402
from mindease.safety import is_crisis  # noqa: E402


@pytest.fixture(scope="module")
def bot():
    return MindEase()


def test_dataset_loads_and_merges_duplicate_tags():
    intents = load_intents(get_settings().dataset_path)
    tags = [i.tag for i in intents]
    assert len(tags) == len(set(tags))
    assert all(i.patterns and i.responses for i in intents)


@pytest.mark.parametrize(
    "text",
    ["I want to kill myself", "I've been feeling suicidal", "I want to end it all", "I feel like hurting myself"],
)
def test_crisis_messages_get_helpline(bot, text):
    assert is_crisis(text)
    reply = bot.respond(text)
    assert reply.source == "crisis"
    assert "14416" in reply.text


@pytest.mark.parametrize("text", ["I'm killing it at work", "this exam is killing me", "I died laughing"])
def test_crisis_detector_avoids_common_idioms(text):
    assert not is_crisis(text)


@pytest.mark.parametrize("text", ["Hi!", "hello", "Thank you!", "bye"])
def test_small_talk(bot, text):
    assert bot.respond(text).source == "smalltalk"


@pytest.mark.parametrize(
    "text,theme",
    [
        ("I feel anxious all the time", "anxiety"),
        ("I got some good news today!", "joy"),
        ("I feel lonely", "lonely"),
        ("I can't stop worrying about tomorrow", "anxiety"),
    ],
)
def test_dataset_matches(bot, text, theme):
    reply = bot.respond(text)
    assert reply.source == "dataset"
    assert reply.theme == theme
    assert "Suggested activity" in reply.text


def test_empty_message(bot):
    assert bot.respond("   ").source == "smalltalk"


@pytest.fixture(scope="module")
def minilm():
    pytest.importorskip("sentence_transformers")
    from mindease.knowledge import MiniLMMatcher

    s = get_settings()
    try:
        return MiniLMMatcher(load_intents(s.dataset_path), s.minilm_threshold, s.minilm_model, s.cache_dir)
    except Exception as exc:  # no internet / model not cached
        pytest.skip(f"MiniLM model unavailable: {exc.__class__.__name__}")


@pytest.mark.parametrize(
    "text,tag_part",
    [
        ("my boyfriend broke up with me", "breakup"),
        ("my grandmother passed away last month", "losing"),
        ("work is overwhelming me", "stress"),
        ("I got some good news today!", "celebration"),
    ],
)
def test_minilm_understands_paraphrases(minilm, text, tag_part):
    match = minilm.best(text)
    assert tag_part in match.intent.tag
    assert match.score >= minilm.threshold


@pytest.mark.parametrize("text", ["what is the capital of france", "write python code to sort a list"])
def test_minilm_rejects_off_topic(minilm, text):
    assert minilm.best(text).score < minilm.threshold
