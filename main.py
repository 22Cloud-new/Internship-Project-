from __future__ import annotations

from pathlib import Path

from src.agent import AutoStreamLeadAgent


def main() -> None:
    kb_path = Path(__file__).resolve().parent / "data" / "knowledge_base.json"
    agent = AutoStreamLeadAgent(kb_path=kb_path)

    print("AutoStream Social-to-Lead Agent")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        response = agent.chat(user_input)
        print(f"Agent: {response}\n")


if __name__ == "__main__":
    main()

