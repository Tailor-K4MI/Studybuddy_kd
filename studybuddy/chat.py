from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from studybuddy.llm import get_llm

MAX_TURNS = 4  # Keep the last 4 exchanges (8 messages: 4 human + 4 AI)

llm = get_llm()
system_prompt = SystemMessage(
    content="You are StudyBuddy, a friendly study helper for beginners."
)
chat_history: list[BaseMessage] = []

# print("StudyBuddy ready! Type 'clear' to reset memory, or 'quit'/'exit' to stop.\n")

def get_llm_response(user_msg):
    global chat_history
    
    if not user_msg:
        return

    if user_msg.lower() in {"quit", "exit"}:
        return("Goodbye!")
        

    if user_msg.lower() == "clear":
        chat_history.clear()
        return("StudyBuddy: Memory cleared! What should we study next?\n")
        

    # Build the payload with the system prompt pinned at index 0
    # user_msg = HumanMessage(content=text)
    messages = [system_prompt, *chat_history, user_msg]

    try:
        reply = llm.invoke(messages)
    except Exception as e:
        return(f"StudyBuddy (error): {e}\n")
        

    # Only update history after a successful reply, then enforce sliding window
    chat_history.extend([user_msg, reply])
    chat_history = chat_history[-(MAX_TURNS * 2) :]

    return (reply.content)