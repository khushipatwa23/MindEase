"""Crisis detection. Checked before anything else so that risk messages always get help resources."""

from __future__ import annotations

import re

_CRISIS_PATTERNS = [
    r"\b(kill|hurt|harm|cut)(ing)?\s+my\s*self\b",
    r"\bsuicid(e|al)\b",
    r"\bend\s+(my|it)\s+(life|all)\b",
    r"\bend\s+it\s+all\b",
    r"\b(want|wanna|going)\s+to\s+die\b",
    r"\bwant\s+to\s+be\s+dead\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\bbetter\s+off\s+dead\b",
    r"\btake\s+my\s+(own\s+)?life\b",
    r"\bself[\s-]?harm\b",
    r"\boverdose\b",
]
_CRISIS_RE = re.compile("|".join(_CRISIS_PATTERNS), re.IGNORECASE)

CRISIS_RESPONSE = (
    "I'm really glad you told me, and I'm so sorry you're carrying this much pain right now. "
    "You deserve support from a real person, right away.\n\n"
    "📞 **Tele-MANAS (India), free and 24×7:** call **14416** or **1-800-891-4416**\n\n"
    "🚨 **If you are in immediate danger:** call **112**\n\n"
    "Outside India, please contact your local emergency number or a crisis line near you.\n\n"
    "If you can, reach out to someone you trust and let them know how you're feeling. "
    "I'm still here to listen. 💜"
)


def is_crisis(text: str) -> bool:
    return bool(_CRISIS_RE.search(text or ""))
