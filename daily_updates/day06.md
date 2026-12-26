# Day 06: Chat History in LLMs
---
![Chat History](<images/Chat History.png>)
---

LLMs are **stateless** by design—every call to `llm.invoke()` starts with a completely blank slate. The model does not actually "remember" your previous messages.

To create the illusion of a continuous conversation, **your application** stores the conversation as a list of role-tagged messages and resends that list on every turn:

- **`SystemMessage`:** Sets the persona, rules, and constraints (stays pinned at the start).
- **`HumanMessage`:** What the user typed.
- **`AIMessage`:** What the model replied.

## Why You Must Manage History Size

If you keep appending messages forever, you run into three problems:

1. **Context Window Overflow:** Once total tokens exceed the model's limit, the request fails or older context gets silently dropped.
2. **Higher Cost & Latency:** Because you resend the full history on *every* turn, token usage grows quadratically over a long chat.
3. **Context Drift:** Irrelevant older messages can distract the model from the current question.

### Common Memory Management Strategies

- **Sliding Window:** Keep only the last *N* turns/messages.
- **Token-Based Trimming:** Keep messages up to a fixed maximum token budget (e.g., using LangChain's `trim_messages`).
- **Summarization:** Compress older turns into a short summary and prepend it to recent messages.

## Example: Clean Chat Loop with Sliding Window Memory

```python
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from studybuddy.llm import get_llm

MAX_TURNS = 4  # Keep the last 4 exchanges (8 messages: 4 human + 4 AI)

llm = get_llm()
system_prompt = SystemMessage(
    content="You are StudyBuddy, a friendly study helper for beginners."
)
chat_history: list[BaseMessage] = []

print("StudyBuddy ready! Type 'clear' to reset memory, or 'quit'/'exit' to stop.\n")

while True:
    try:
        text = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break

    if not text:
        continue

    if text.lower() in {"quit", "exit"}:
        print("Goodbye!")
        break

    if text.lower() == "clear":
        chat_history.clear()
        print("StudyBuddy: Memory cleared! What should we study next?\n")
        continue

    # Build the payload with the system prompt pinned at index 0
    user_msg = HumanMessage(content=text)
    messages = [system_prompt, *chat_history, user_msg]

    try:
        reply = llm.invoke(messages)
    except Exception as e:
        print(f"StudyBuddy (error): {e}\n")
        continue

    # Only update history after a successful reply, then enforce sliding window
    chat_history.extend([user_msg, reply])
    chat_history = chat_history[-(MAX_TURNS * 2) :]

    print(f"StudyBuddy: {reply.content}\n")
```

## Key Best Practices

- **Keep `SystemMessage` separate:** Store the system prompt outside the sliced history list so slicing never duplicates or accidentally drops it.
- **Update history atomically:** Only append `HumanMessage` and `AIMessage` *after* `llm.invoke()` succeeds, keeping user/assistant pairs aligned.
- **Prefer token-based trimming in production:** As your app grows, replace manual list slicing with LangChain's `trim_messages` utility to protect against massive single-message inputs.