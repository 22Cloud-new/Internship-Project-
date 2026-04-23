from __future__ import annotations

from typing import List, Literal, Optional, TypedDict

Intent = Literal["casual_greeting", "product_inquiry", "high_intent_lead"]


class LeadData(TypedDict):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class AgentState(TypedDict, total=False):
    user_message: str
    intent: Intent
    retrieved_chunks: List[str]
    response: str
    history: List[Message]
    lead: LeadData
    missing_fields: List[str]
    waiting_for: Optional[str]
    lead_captured: bool
    tool_result: Optional[dict]

