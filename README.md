# AutoStream Social-to-Lead Agent

This project implements a conversational AI agent for the fictional SaaS product **AutoStream**.  
The agent can:
- classify user intent (`casual_greeting`, `product_inquiry`, `high_intent_lead`)
- answer questions from a local knowledge base (RAG)
- collect lead data (`name`, `email`, `platform`)
- call `mock_lead_capture(name, email, platform)` only after all required fields are collected

## 1. Run Locally

### Prerequisites
- Python 3.9+

### Install
```bash
pip install -r requirements.txt
```

### Optional LLM Setup
To enable LLM-generated responses (default model: `gpt-4o-mini`):
```bash
set OPENAI_API_KEY=your_key_here
set OPENAI_MODEL=gpt-4o-mini
```
If no API key is set, the agent uses a deterministic fallback response generator.

### Start Chat
```bash
python main.py
```

### Run Tests
```bash
python -m unittest discover -s tests -v
```

## 2. Architecture Explanation (About 200 Words)

I chose **LangGraph** because this assignment is state-heavy and has strict action gating rules.  
Instead of a single prompt-response loop, the conversation is modeled as a small graph with three nodes: intent detection, retrieval, and response/tool execution. This structure makes control flow explicit and testable, especially for the requirement that lead capture must not run early.

State is persisted across turns in an `AgentState` object containing intent, retrieved context, lead fields, waiting field, capture status, and conversation history. During each turn, the graph receives the latest user message plus prior state, updates intent and retrieval context, then decides the next response. If high intent is detected, the agent enters lead-collection mode and asks for missing values in sequence. The tool call is guarded by a missing-field check, so `mock_lead_capture` executes only when `name`, `email`, and `platform` are all present.

RAG is implemented with a local JSON knowledge base and a lightweight lexical retriever that scores knowledge chunks against the user query. This keeps the retrieval layer offline, transparent, and easy to validate, while still demonstrating retrieval-augmented generation behavior.

## 3. WhatsApp Deployment via Webhooks

To deploy this on WhatsApp, I would use **Meta WhatsApp Cloud API** with a webhook endpoint:
1. Configure a webhook URL (for incoming message events) in Meta Developer settings.
2. Expose a backend API endpoint (FastAPI/Flask) that verifies webhook tokens and receives incoming message payloads.
3. Map each WhatsApp sender ID (phone number) to a stored agent session state (Redis or database) so memory survives across multiple turns.
4. Pass incoming text to the LangGraph agent and store updated state after each turn.
5. Send agent responses back to users through the WhatsApp send-message endpoint.
6. On successful lead capture, push lead data into CRM (or internal lead API) asynchronously.

This architecture preserves conversation memory, supports horizontal scaling, and cleanly separates messaging transport from agent logic.

## 4. Project Structure

```
autostream_social_to_lead_agent/
├── data/
│   └── knowledge_base.json
├── src/
│   ├── agent.py
│   ├── intents.py
│   ├── models.py
│   ├── rag.py
│   └── tools.py
├── tests/
│   └── test_agent_flow.py
├── main.py
├── README.md
└── requirements.txt
```

