# Day 07: Building a Multi-Page AI Study App in Streamlit

In Streamlit, the entire Python script **reruns from top to bottom** on every user interaction. Storing chat history or page data in a normal Python list causes it to reset on every message or button click.

To build a persistent, multi-page AI app, you combine four core Streamlit primitives:

- **`st.session_state`:** Persists variables (like chat history, active page, and generated study materials) across reruns for the current browser session.
- **`st.chat_message(role)`:** Renders messages in styled chat bubbles (`"user"` or `"assistant"`).
- **`st.chat_input()`:** Pins a chat input box at the bottom of the screen.
- **`@st.cache_resource`:** Keeps heavy objects like the LLM client initialized across reruns instead of recreating them on every click.

---

## Multi-Page Architecture with Separate Session Storage

To support **Chat**, **Explain**, **Flashcards**, and **Quiz** without losing data when switching views:

1. Track the active view in `st.session_state.page`.
2. Give each page its own dedicated `st.session_state` key (`chat_messages`, `explain_history`, `flashcards_data`, `quiz_data`).
3. Use `on_click` callbacks on sidebar buttons so the page state updates *before* the script reruns.

---

## Complete Example (`app.py`)

```python
# pip install streamlit      then run:  streamlit run app.py
import streamlit as st
from chat import get_llm_response
from schemas import make_card, make_quiz
from chains import get_explain_chain, get_topic_chain
# from llm import get_llm

# SYSTEM = {"role": "system", "content": "You are StudyBuddy, a friendly study helper."}

st.set_page_config(page_title="StudyBuddy", page_icon="📚")
st.title("Studdybuddy")

# Initialize active page + separate session storage for each page
if "page" not in st.session_state:
    st.session_state.page = "chat"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "explain_history" not in st.session_state:
    st.session_state.explain_history = []
if "flashcards_data" not in st.session_state:
    st.session_state.flashcards_data = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = []

def set_page(page_name: str):
    st.session_state.page = page_name



# Sidebar Navigation Buttons
with st.sidebar:
    st.header("Navigation")
    st.button(
        "💬 Chat",
        use_container_width=True,
        type="primary" if st.session_state.page == "chat" else "secondary",
        on_click=set_page,
        args=("chat",),
        
    )
    st.button(
        "📖 Explain",
        use_container_width=True,
        type="primary" if st.session_state.page == "explain" else "secondary",
        on_click=set_page,
        args=("explain",),
    )
    st.button(
        "🗂️ Flashcards",
        use_container_width=True,
        type="primary" if st.session_state.page == "flashcards" else "secondary",
        on_click=set_page,
        args=("flashcards",),
    )
    st.button(
        "📝 Quiz",
        use_container_width=True,
        type="primary" if st.session_state.page == "quiz" else "secondary",
        on_click=set_page,
        args=("quiz",),
    )

    st.divider()
    if st.button("Clear Current Page", use_container_width=True):
        page = st.session_state.page
        if page == "chat":
            st.session_state.messages = []
        elif page == "explain":
            st.session_state.explain_history = []
        elif page == "flashcards":
            st.session_state.flashcards_data = []
        elif page == "quiz":
            st.session_state.quiz_data = []
        st.rerun()

if st.session_state.page == "chat":
    st.header("💬 Chat")
    st.subheader("StudyBuddy ready! Type 'clear' to reset memory, or 'quit'/'exit' to stop.")

    for m in st.session_state.messages:
        st.chat_message(m["role"]).write(m["content"])

    if prompt := st.chat_input("Ask me anything you are studying"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)
        reply = get_llm_response(prompt)  #------------------------------------> function logic in chat.py 
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.chat_message("assistant").write(reply)


elif st.session_state.page == "explain":
    st.header("📖 Explain a Topic")
    topic = st.text_input("Enter a topic to explain:")
    level = st.selectbox("Level", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Explain") and topic.strip():
        with st.spinner("Generating explanation..."):

            topics = [item.strip() for item in topic.split(",") if item.strip()]
            # for a single topic
            if len(topics) == 1:
                st.session_state.explain_history.append(
                    {"level": level, "topic": topic, "content": get_explain_chain(level, topic)} #------------------------------------>  function logic in chains.py
                )

            # for multiple topic seperated by commas
            elif len(topics) > 1:
                st.session_state.explain_history.append(
                    {"level": level, "topic": topic, "content": get_topic_chain(level, topics)} #------------------------------------> function logic in chains.py
                )
            

    for item in reversed(st.session_state.explain_history):
        with st.expander(f"{item['topic']} ({item['level']})", expanded=True):
            st.markdown(item["content"])

elif st.session_state.page == "flashcards":
    st.header("🗂️ Flashcards")
    topic_card = st.text_input("Enter a topic for flashcards:")

    if st.button("Generate Flashcards") and topic_card.strip():
        with st.spinner("Creating flashcards..."):        
            st.session_state.flashcards_data.append({"topic": topic_card, "content": make_card(topic_card)}) #------------------------------------> function logic in schemas.py

    if st.session_state.flashcards_data:
        for item in reversed(st.session_state.flashcards_data):
                with st.expander(f"{item['topic']} ", expanded=True):                    
                    for card in item["content"].cards: 
                        st.markdown(f"**Q:** {card.question}")
                        st.markdown(f"**A:** {card.answer}")

elif st.session_state.page == "quiz":
    st.header("📝 Quiz")
    topic_quiz = st.text_input("Enter a topic for a quiz:")

    if st.button("Generate Quiz") and topic_quiz.strip():
        with st.spinner("Building quiz..."):        
            st.session_state.quiz_data.append({"topic": topic_quiz, "content":  make_quiz(topic_quiz)}) #---------------------------> function logic in schemas.py

    if st.session_state.quiz_data:
        for item in reversed(st.session_state.quiz_data):
            with st.expander(f"{item['topic']} ", expanded=True):
                for card in item["content"].cards:
                    st.markdown(f"**Q:** {card.question}")
                    for i, opt in enumerate(card.options, start=1):
                        st.markdown(f"  {i}. {opt}")
                    st.markdown(f"**A:** {card.answer}")
        
```

---

## Key Takeaways

- **UI Memory vs. LLM Memory:** `st.session_state.chat_messages` displays the full conversation in the UI, while `recent` slices only the last `MAX_TURNS` exchanges sent to the LLM to control token usage and latency.
- **Isolated Page State:** Separate `session_state` keys ensure generating flashcards or a quiz never overwrites chat history or saved explanations.
- **Browser Refresh Limitation:** `st.session_state` resets when the browser tab is refreshed. For permanent persistence across reloads, store messages in a local SQLite database or JSON file.