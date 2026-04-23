# agent.py

import os
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from rag import retrieve_context
from tools import mock_lead_capture
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────
# 1. STATE DEFINITION
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    messages: List               # full conversation history
    intent: str                  # "greeting" | "inquiry" | "high_intent"
    lead_name: str
    lead_email: str
    lead_platform: str
    lead_captured: bool
    awaiting: str                # which field we're currently asking for


# ─────────────────────────────────────────────
# 2. LLM SETUP
# ─────────────────────────────────────────────

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",   # fast & cheap
    temperature=0.4,
    google_api_key=os.environ.get("GEMINI_API_KEY")
)


# ─────────────────────────────────────────────
# 3. INTENT CLASSIFIER NODE
# ─────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    """Uses LLM to classify the latest user message intent."""
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content
            break

    classification_prompt = f"""Classify the user's intent into exactly one of these three categories:
- "greeting"      : casual hello or off-topic message
- "inquiry"       : asking about product, pricing, features, or policies
- "high_intent"   : ready to sign up, buy, try, or start a plan

User message: "{last_user_msg}"

Reply with ONLY one word: greeting, inquiry, or high_intent."""

    result = llm.invoke([
    SystemMessage(content="You are an intent classifier."),
    HumanMessage(content=classification_prompt)
])
    intent = result.content.strip().lower()

    # Normalize
    if "high" in intent or "sign" in intent or "buy" in intent:
        intent = "high_intent"
    elif "inquiry" in intent or "question" in intent:
        intent = "inquiry"
    else:
        intent = "greeting"

    state["intent"] = intent
    return state


# ─────────────────────────────────────────────
# 4. ROUTER — decides which node runs next
# ─────────────────────────────────────────────

def route(state: AgentState) -> str:
    if state.get("lead_captured"):
        return "end"
    if state.get("awaiting"):
        return "collect_lead"
    if state["intent"] == "high_intent":
        return "collect_lead"
    if state["intent"] == "inquiry":
        return "rag_response"
    return "greeting_response"


# ─────────────────────────────────────────────
# 5. GREETING NODE
# ─────────────────────────────────────────────

def greeting_response(state: AgentState) -> AgentState:
    response = llm.invoke([
        SystemMessage(content=(
            "You are a friendly sales assistant for AutoStream, a SaaS video editing tool. "
            "Greet the user warmly and briefly mention you can help with pricing, features, and getting started."
        )),
        *state["messages"]
    ])
    state["messages"].append(AIMessage(content=response.content))
    return state


# ─────────────────────────────────────────────
# 6. RAG RESPONSE NODE
# ─────────────────────────────────────────────

def rag_response(state: AgentState) -> AgentState:
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content
            break

    context = retrieve_context(last_user_msg)

    system_prompt = f"""You are a knowledgeable sales assistant for AutoStream.
Answer the user's question using ONLY the context below. Be concise and helpful.
If the user seems interested in signing up, encourage them.

CONTEXT:
{context}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        *state["messages"]
    ])
    state["messages"].append(AIMessage(content=response.content))
    return state


# ─────────────────────────────────────────────
# 7. LEAD COLLECTION NODE
# ─────────────────────────────────────────────

def collect_lead(state: AgentState) -> AgentState:
    # Get the last user message
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content.strip()
            break

    # Fill in whichever field we were waiting for
    awaiting = state.get("awaiting", "")

    if awaiting == "name":
        state["lead_name"] = last_user_msg
        state["awaiting"] = "email"
    elif awaiting == "email":
        state["lead_email"] = last_user_msg
        state["awaiting"] = "platform"
    elif awaiting == "platform":
        state["lead_platform"] = last_user_msg
        state["awaiting"] = ""
    else:
        # First time detecting high intent — start collection
        state["awaiting"] = "name"

    # Decide what to ask next or fire the tool
    if state["awaiting"] == "name":
        reply = "Great, I'd love to get you started with AutoStream! 🎬\nCould I get your **full name** first?"
    elif state["awaiting"] == "email":
        reply = f"Nice to meet you, {state['lead_name']}! What's your **email address**?"
    elif state["awaiting"] == "platform":
        reply = f"Perfect! And which **creator platform** do you primarily use? (e.g., YouTube, Instagram, TikTok)"
    else:
        # All three collected — fire the tool
        result = mock_lead_capture(
            name=state["lead_name"],
            email=state["lead_email"],
            platform=state["lead_platform"]
        )
        reply = (
            f"🎉 You're all set, {state['lead_name']}! "
            f"Our team will reach out to your email **{state['lead_email']}** shortly.\n"
            f"Welcome to AutoStream — the best video editing tool for {state['lead_platform']} creators!"
        )
        state["lead_captured"] = True

    state["messages"].append(AIMessage(content=reply))
    return state


# ─────────────────────────────────────────────
# 8. BUILD THE LANGGRAPH
# ─────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("greeting_response", greeting_response)
    graph.add_node("rag_response", rag_response)
    graph.add_node("collect_lead", collect_lead)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges("classify_intent", route, {
        "greeting_response": "greeting_response",
        "rag_response": "rag_response",
        "collect_lead": "collect_lead",
        "end": END
    })

    graph.add_edge("greeting_response", END)
    graph.add_edge("rag_response", END)
    graph.add_edge("collect_lead", END)

    return graph.compile()


# ─────────────────────────────────────────────
# 9. MAIN CHAT LOOP
# ─────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  AutoStream AI Sales Agent")
    print("  Type 'quit' to exit")
    print("=" * 50)

    agent = build_graph()

    # Initialize state
    state: AgentState = {
        "messages": [],
        "intent": "",
        "lead_name": "",
        "lead_email": "",
        "lead_platform": "",
        "lead_captured": False,
        "awaiting": ""
    }

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye! 👋")
            break
        if not user_input:
            continue

        state["messages"].append(HumanMessage(content=user_input))
        state = agent.invoke(state)

        # Print last AI message
        for m in reversed(state["messages"]):
            if isinstance(m, AIMessage):
                print(f"\nAgent: {m.content}")
                break

        if state.get("lead_captured"):
            print("\n[Session complete — lead successfully captured]")
            break


if __name__ == "__main__":
    main()