from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from langgraph.graph import END, StateGraph

from .intents import classify_intent
from .models import AgentState, LeadData
from .rag import load_knowledge_documents, retrieve_relevant_chunks
from .tools import mock_lead_capture

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
NAME_PATTERN = re.compile(
    r"(?:my name is|i am|i'm|this is)\s+([A-Za-z][A-Za-z\s'-]{1,40})",
    re.IGNORECASE,
)

KNOWN_PLATFORMS = {
    "youtube": "YouTube",
    "instagram": "Instagram",
    "tiktok": "TikTok",
    "facebook": "Facebook",
    "twitch": "Twitch",
    "x": "X",
    "twitter": "Twitter",
    "linkedin": "LinkedIn",
}

FIELD_PROMPTS = {
    "name": "Great choice. I can help you get started on AutoStream Pro. What is your name?",
    "email": "Thanks. Could you share your email address so I can capture your lead?",
    "platform": "Awesome. Which creator platform do you primarily use (YouTube, Instagram, TikTok, etc.)?",
}


def _empty_lead() -> LeadData:
    return {
        "name": None,
        "email": None,
        "platform": None,
    }


class AutoStreamLeadAgent:
    def __init__(self, kb_path: Path, use_llm: bool = True) -> None:
        self.kb_documents = load_knowledge_documents(kb_path)
        self.history = []
        self.lead: LeadData = _empty_lead()
        self.waiting_for: Optional[str] = None
        self.lead_captured = False
        self.last_tool_result: Optional[dict] = None
        self.llm = self._maybe_init_llm(use_llm=use_llm)
        self.graph = self._build_graph()

    @staticmethod
    def _maybe_init_llm(use_llm: bool):
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from langchain_openai import ChatOpenAI

            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            return ChatOpenAI(model=model_name, temperature=0.2)
        except Exception:
            return None

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("detect_intent", self._detect_intent_node)
        workflow.add_node("retrieve_context", self._retrieve_context_node)
        workflow.add_node("respond", self._respond_node)

        workflow.set_entry_point("detect_intent")
        workflow.add_edge("detect_intent", "retrieve_context")
        workflow.add_edge("retrieve_context", "respond")
        workflow.add_edge("respond", END)
        return workflow.compile()

    def _detect_intent_node(self, state: AgentState) -> dict:
        lead_started = any((state.get("lead") or _empty_lead()).values())
        intent = classify_intent(
            state["user_message"],
            waiting_for=state.get("waiting_for"),
            lead_started=lead_started,
        )
        return {"intent": intent}

    def _retrieve_context_node(self, state: AgentState) -> dict:
        if state["intent"] in {"product_inquiry", "high_intent_lead"}:
            retrieved = retrieve_relevant_chunks(state["user_message"], self.kb_documents, top_k=2)
            return {"retrieved_chunks": retrieved}
        return {"retrieved_chunks": []}

    def _extract_name(self, message: str, waiting_for: Optional[str]) -> Optional[str]:
        match = NAME_PATTERN.search(message)
        if match:
            candidate = match.group(1).strip(" .,!?")
            return self._normalize_name(candidate)

        if waiting_for == "name":
            plain = message.strip(" .,!?")
            if re.fullmatch(r"[A-Za-z][A-Za-z\s'-]{1,40}", plain):
                return self._normalize_name(plain)
        return None

    @staticmethod
    def _normalize_name(value: str) -> str:
        return " ".join(part.capitalize() for part in value.split())

    def _extract_platform(self, message: str, waiting_for: Optional[str]) -> Optional[str]:
        text = message.lower()
        for key, value in KNOWN_PLATFORMS.items():
            if re.search(rf"\b{re.escape(key)}\b", text):
                return value

        if waiting_for == "platform":
            fallback = message.strip(" .,!?")
            if 2 <= len(fallback) <= 30 and fallback.isascii():
                return fallback
        return None

    def _extract_lead_fields(self, message: str, waiting_for: Optional[str]) -> LeadData:
        extracted = _empty_lead()
        email_match = EMAIL_PATTERN.search(message)
        if email_match:
            extracted["email"] = email_match.group(0)
        extracted["name"] = self._extract_name(message, waiting_for)
        extracted["platform"] = self._extract_platform(message, waiting_for)
        return extracted

    @staticmethod
    def _missing_fields(lead: LeadData) -> list[str]:
        fields = []
        for field in ("name", "email", "platform"):
            if not lead.get(field):
                fields.append(field)
        return fields

    def _build_inquiry_response(self, state: AgentState) -> str:
        chunks = state.get("retrieved_chunks") or []
        if not chunks:
            return (
                "I can help with AutoStream plans, features, and policies. "
                "Ask me about pricing, support, refunds, or plan comparisons."
            )

        if self.llm:
            context = "\n".join(f"- {chunk}" for chunk in chunks)
            prompt = (
                "You are a sales assistant for AutoStream.\n"
                "Answer only from the knowledge context below.\n"
                "Be concise and factual, and end with one short follow-up question.\n\n"
                f"User message: {state['user_message']}\n"
                f"Knowledge context:\n{context}"
            )
            try:
                llm_output = self.llm.invoke(prompt)
                if hasattr(llm_output, "content") and llm_output.content:
                    return str(llm_output.content).strip()
            except Exception:
                pass

        bullets = "\n".join(f"- {chunk}" for chunk in chunks)
        return (
            "Here is what I found from the AutoStream knowledge base:\n"
            f"{bullets}\n"
            "Would you like a quick recommendation between Basic and Pro?"
        )

    def _respond_node(self, state: AgentState) -> dict:
        lead = state.get("lead") or _empty_lead()
        waiting_for = state.get("waiting_for")

        extracted = self._extract_lead_fields(state["user_message"], waiting_for)
        merged_lead: LeadData = {
            "name": lead.get("name") or extracted.get("name"),
            "email": lead.get("email") or extracted.get("email"),
            "platform": lead.get("platform") or extracted.get("platform"),
        }

        in_lead_flow = bool(waiting_for) or state["intent"] == "high_intent_lead"
        if in_lead_flow:
            missing = self._missing_fields(merged_lead)
            if missing:
                next_field = missing[0]
                return {
                    "lead": merged_lead,
                    "missing_fields": missing,
                    "waiting_for": next_field,
                    "lead_captured": False,
                    "tool_result": None,
                    "response": FIELD_PROMPTS[next_field],
                }

            if not state.get("lead_captured"):
                tool_result = mock_lead_capture(
                    merged_lead["name"] or "",
                    merged_lead["email"] or "",
                    merged_lead["platform"] or "",
                )
                response = (
                    f"Perfect, thanks {merged_lead['name']}. "
                    "I have captured your details and our team will reach out soon."
                )
                return {
                    "lead": merged_lead,
                    "missing_fields": [],
                    "waiting_for": None,
                    "lead_captured": True,
                    "tool_result": tool_result,
                    "response": response,
                }

            return {
                "lead": merged_lead,
                "missing_fields": [],
                "waiting_for": None,
                "lead_captured": True,
                "tool_result": None,
                "response": "Your lead has already been captured. Do you want to review plan details again?",
            }

        if state["intent"] == "casual_greeting":
            return {
                "lead": merged_lead,
                "waiting_for": None,
                "tool_result": None,
                "response": (
                    "Hi! I can help with AutoStream pricing, features, and policies. "
                    "What would you like to know?"
                ),
            }

        return {
            "lead": merged_lead,
            "waiting_for": None,
            "tool_result": None,
            "response": self._build_inquiry_response(state),
        }

    def chat(self, user_message: str) -> str:
        state_input: AgentState = {
            "user_message": user_message,
            "history": self.history,
            "lead": self.lead,
            "waiting_for": self.waiting_for,
            "lead_captured": self.lead_captured,
        }
        result: AgentState = self.graph.invoke(state_input)
        response = result["response"]

        self.history = [
            *self.history,
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": response},
        ]
        self.lead = result.get("lead", self.lead)
        self.waiting_for = result.get("waiting_for")
        self.lead_captured = result.get("lead_captured", self.lead_captured)
        self.last_tool_result = result.get("tool_result")
        return response

