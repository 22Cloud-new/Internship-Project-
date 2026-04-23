from __future__ import annotations

import re
from typing import Optional

from .models import Intent

GREETING_PATTERN = re.compile(
    r"\b(hi|hello|hey|yo|good morning|good afternoon|good evening)\b", re.IGNORECASE
)
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

INQUIRY_KEYWORDS = {
    "price",
    "pricing",
    "cost",
    "plan",
    "plans",
    "feature",
    "features",
    "support",
    "refund",
    "policy",
    "resolution",
    "caption",
    "captions",
    "basic",
    "pro",
    "month",
    "monthly",
}

HIGH_INTENT_PHRASES = (
    "sign up",
    "signup",
    "get started",
    "start trial",
    "buy",
    "subscribe",
    "i want to try",
    "ready to start",
    "interested in pro",
    "i'll take",
    "book demo",
)

PLATFORMS = ("youtube", "instagram", "tiktok", "facebook", "twitch", "x", "twitter")


def _contains_contact_or_platform(text: str) -> bool:
    if EMAIL_PATTERN.search(text):
        return True
    return any(platform in text for platform in PLATFORMS)


def classify_intent(
    message: str,
    waiting_for: Optional[str] = None,
    lead_started: bool = False,
) -> Intent:
    text = message.strip().lower()
    if waiting_for:
        return "high_intent_lead"

    if lead_started and _contains_contact_or_platform(text):
        return "high_intent_lead"

    if any(phrase in text for phrase in HIGH_INTENT_PHRASES):
        return "high_intent_lead"

    if any(keyword in text for keyword in INQUIRY_KEYWORDS):
        return "product_inquiry"

    if GREETING_PATTERN.search(text):
        return "casual_greeting"

    if "?" in text:
        return "product_inquiry"

    return "casual_greeting"

