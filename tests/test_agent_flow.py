from __future__ import annotations

import unittest
from pathlib import Path

from src.agent import AutoStreamLeadAgent


class AgentFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        kb_path = Path(__file__).resolve().parents[1] / "data" / "knowledge_base.json"
        self.agent = AutoStreamLeadAgent(kb_path=kb_path, use_llm=False)

    def test_pricing_then_capture_flow(self) -> None:
        first_reply = self.agent.chat("Hi, tell me about your pricing.")
        self.assertIn("Basic", first_reply)
        self.assertIn("Pro", first_reply)
        self.assertIsNone(self.agent.last_tool_result)

        second_reply = self.agent.chat(
            "That sounds good, I want to try the Pro plan for my YouTube channel."
        )
        self.assertIn("name", second_reply.lower())
        self.assertIsNone(self.agent.last_tool_result)

        third_reply = self.agent.chat("My name is Aditi")
        self.assertIn("email", third_reply.lower())
        self.assertIsNone(self.agent.last_tool_result)

        fourth_reply = self.agent.chat("aditi@example.com")
        if self.agent.last_tool_result is None:
            self.assertIn("platform", fourth_reply.lower())
            final_reply = self.agent.chat("YouTube")
            self.assertIn("captured", final_reply.lower())
            self.assertIsNotNone(self.agent.last_tool_result)
        else:
            self.assertIn("captured", fourth_reply.lower())

    def test_tool_not_called_prematurely(self) -> None:
        self.agent.chat("I want to sign up for AutoStream Pro.")
        self.agent.chat("Rahul")
        self.assertIsNone(self.agent.last_tool_result)


if __name__ == "__main__":
    unittest.main()
