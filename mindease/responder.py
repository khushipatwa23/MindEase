"""Turns a user message into a MindEase reply.

Order of checks:
1. Crisis language    -> helpline resources (always first)
2. Small talk         -> short friendly reply
3. Dataset match      -> curated response + activity + reminder
4. Falcon (optional)  -> generated reply for anything the dataset doesn't cover
5. Gentle fallback    -> invite the user to share more
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

from .config import Settings, get_settings
from .knowledge import build_matcher, load_intents
from .llm import FalconResponder
from .safety import CRISIS_RESPONSE, is_crisis

log = logging.getLogger(__name__)

GREETINGS = {"hi", "hello", "hey", "hii", "hey there", "hello there", "good morning", "good afternoon", "good evening"}
THANKS = {"thanks", "thank you", "thx", "thankyou", "thank you so much", "thanks a lot", "ty"}
GOODBYES = {"bye", "goodbye", "see you", "see ya", "good night", "gn", "bye bye"}

GREETING_RESPONSES = [
    "Hello! 🌸 I'm glad you're here. How are you feeling today?",
    "Hi! 💜 It's nice to hear from you. What's on your mind?",
    "Hello! 🤗 How has your day been going?",
]
THANKS_RESPONSES = ["You're welcome! 💜", "Anytime. I'm here to listen.", "Of course! 🌸"]
GOODBYE_RESPONSES = [
    "Take care of yourself. 💜",
    "Goodbye! Remember to be kind to yourself. 🌸",
    "Take care! I'll be here whenever you need to talk.",
]
FALLBACK_RESPONSES = [
    "I'm here to listen. Could you tell me a little more about what you're feeling? 💜",
    "Thank you for sharing that with me. What's been weighing on you the most?",
    "I want to understand. How has this been affecting your day?",
]

MOTIVATIONAL_TIPS = [
    "You are stronger than you think.",
    "Every step forward, no matter how small, is progress.",
    "Your feelings are valid. Take your time to heal.",
    "Rest is productive too.",
    "Speak kindly to yourself today.",
    "Progress over perfection.",
    "You are not alone.",
    "Small wins are still wins.",
    "It's okay to ask for help.",
    "Be gentle with yourself.",
    "Take life one breath at a time.",
]
SELF_CARE_ACTIVITIES = [
    "Take a 10-minute walk outside",
    "Write down three things you're grateful for",
    "Stretch for 5 minutes",
    "Drink a glass of water and take five slow breaths",
    "Listen to your favourite song",
    "Text a friend you haven't spoken to in a while",
]

# Dataset intents whose messages should always get helpline resources.
CRISIS_TAGS = {"sad_selfharm"}

_PUNCT = re.compile(r"[^\w\s']")


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


@dataclass
class Reply:
    text: str
    source: str  # crisis | smalltalk | dataset | llm | fallback
    theme: str | None = None
    score: float | None = None


class MindEase:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.intents = load_intents(self.settings.dataset_path)
        self.matcher = build_matcher(self.intents, self.settings)
        self.llm = FalconResponder(self.settings) if self.settings.llm == "falcon" else None
        log.info(
            "MindEase ready: %d intents, %d patterns, matcher=%s, llm=%s",
            len(self.intents),
            len(self.matcher.patterns),
            self.matcher.name,
            "falcon" if self.llm and self.llm.available else "off",
        )

    @property
    def mode(self) -> str:
        llm = "Falcon-7B + LoRA" if self.llm and self.llm.available else "off"
        return f"matcher: {self.matcher.name} · generative fallback: {llm}"

    def respond(self, message: str) -> Reply:
        message = (message or "").strip()
        if not message:
            return Reply("Please tell me what's on your mind. 💜", "smalltalk")

        if is_crisis(message):
            return Reply(CRISIS_RESPONSE, "crisis", theme="crisis")

        norm = _normalise(message)
        if norm in GREETINGS:
            return Reply(random.choice(GREETING_RESPONSES), "smalltalk")
        if norm in THANKS:
            return Reply(random.choice(THANKS_RESPONSES), "smalltalk")
        if norm in GOODBYES:
            return Reply(random.choice(GOODBYE_RESPONSES), "smalltalk")

        match = self.matcher.best(message)
        log.debug("match=%s score=%.3f pattern=%r", match.intent.tag, match.score, match.pattern)

        if match.score >= self.matcher.threshold:
            intent = match.intent
            if intent.tag in CRISIS_TAGS:
                return Reply(CRISIS_RESPONSE, "crisis", theme="crisis", score=match.score)
            activity = random.choice(intent.activities or SELF_CARE_ACTIVITIES)
            reminder = random.choice(intent.follow_up_questions or MOTIVATIONAL_TIPS)
            text = (
                f"{random.choice(intent.responses)}\n\n"
                f"✨ **Suggested activity:** {activity}\n\n"
                f"💡 **A little reminder:** {reminder}"
            )
            return Reply(text, "dataset", theme=intent.category, score=match.score)

        if self.llm is not None:
            generated = self.llm.generate(message)
            if generated:
                return Reply(generated, "llm", score=match.score)

        return Reply(random.choice(FALLBACK_RESPONSES), "fallback", score=match.score)
