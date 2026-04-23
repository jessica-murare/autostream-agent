# rag.py

import json

def load_knowledge_base(path: str = "knowledge_base.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)

def retrieve_context(query: str) -> str:
    """
    Simple keyword-based retrieval from the knowledge base.
    Returns a formatted string of relevant context for the LLM.
    """
    kb = load_knowledge_base()
    query_lower = query.lower()
    context_parts = []

    # Always include company description
    context_parts.append(f"Company: {kb['company']} - {kb['description']}")

    # Pricing / plan keywords
    if any(word in query_lower for word in ["price", "pricing", "plan", "cost", "basic", "pro", "cheap", "how much"]):
        context_parts.append("\n--- Pricing Plans ---")
        for plan in kb["plans"]:
            features = "\n    - ".join(plan["features"])
            context_parts.append(
                f"\n{plan['name']}: {plan['price']}\nFeatures:\n    - {features}"
            )

    # Policy keywords
    if any(word in query_lower for word in ["refund", "support", "policy", "cancel", "help"]):
        context_parts.append("\n--- Policies ---")
        for policy in kb["policies"]:
            context_parts.append(f"- {policy}")

    # FAQ keywords
    if any(word in query_lower for word in ["trial", "upgrade", "platform", "youtube", "instagram", "tiktok", "free"]):
        context_parts.append("\n--- FAQs ---")
        for faq in kb["faqs"]:
            context_parts.append(f"Q: {faq['question']}\nA: {faq['answer']}")

    # Fallback: return everything
    if len(context_parts) == 1:
        context_parts.append("\n--- Pricing Plans ---")
        for plan in kb["plans"]:
            features = "\n    - ".join(plan["features"])
            context_parts.append(f"\n{plan['name']}: {plan['price']}\nFeatures:\n    - {features}")
        context_parts.append("\n--- Policies ---")
        for policy in kb["policies"]:
            context_parts.append(f"- {policy}")

    return "\n".join(context_parts)