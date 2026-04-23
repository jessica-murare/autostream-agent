# AutoStream AI Sales Agent

A Conversational AI Agent that converts social media conversations into qualified leads using LangGraph, RAG, and tool execution.

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/jessica-murare/autostream-agent
cd autostream-agent

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Run the agent
python agent.py
```

## Architecture (~200 words)

This agent is built using **LangGraph** — a graph-based orchestration framework from LangChain. LangGraph was chosen over AutoGen because it offers **explicit state management** via a typed `AgentState` dictionary, deterministic node routing via conditional edges, and a clean separation of concerns between classification, retrieval, and tool execution.

**State Management:** A single `AgentState` TypedDict flows through every node in the graph. It stores the full conversation history (`messages`), the classified `intent`, lead fields (`lead_name`, `lead_email`, `lead_platform`), and an `awaiting` field that tracks which piece of information is currently being collected. This state persists across all turns of the conversation.

**Graph Flow:** Every user message enters the `classify_intent` node first, which uses the LLM to detect intent. A router then directs to one of three nodes: `greeting_response` (casual), `rag_response` (inquiry using local JSON knowledge base), or `collect_lead` (high intent). The `collect_lead` node progressively collects name → email → platform before firing `mock_lead_capture()`.

**RAG Pipeline:** Product and pricing data is stored in `knowledge_base.json`. The `retrieve_context()` function performs keyword-based retrieval, injecting only the relevant context into the LLM's system prompt.

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp:

1. **Register with Meta for Developers** and create a WhatsApp Business App.
2. **Set up a Webhook URL** (e.g., using FastAPI or Flask) that Meta will POST incoming messages to.
3. **Parse the incoming webhook payload** to extract the user's phone number and message text.
4. **Pass the message to the LangGraph agent** — maintain per-user state using the phone number as a session key (e.g., a dict or Redis store).
5. **Send the agent's reply back** via the WhatsApp Cloud API using a POST request with the response text.
6. **Deploy on a server** (e.g., Render, Railway, or AWS EC2) with HTTPS so Meta can reach your webhook.

```python
# Minimal FastAPI webhook example
from fastapi import FastAPI, Request
app = FastAPI()

user_states = {}  # phone_number -> AgentState

@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()
    phone = data["from"]
    message = data["text"]["body"]
    # Run agent, persist state by phone number
    # Send reply back via WhatsApp Cloud API
```