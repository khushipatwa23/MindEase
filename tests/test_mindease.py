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
