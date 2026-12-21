# Day 01: Intro into AI Agents

![AI Agent Basics](<images/AI Agents basics.png>)

## AI (Artificial Intelligence)

Artificial Intelligence (AI) is the broad umbrella field of computer science focused on building machines that can perform tasks typically requiring human intelligence—such as reasoning, perception, and decision-making.

- **Rule-Based Systems:** Early AI relied on explicit, hand-coded `if-then` rules (like a basic chess engine or thermostat). These systems follow fixed logic and do not learn from experience.
- **The Umbrella Concept:** All Machine Learning, Generative AI, and AI Agents fall under AI, though not all AI uses learning models.

## ML (Machine Learning)

Machine Learning (ML) is a subset of AI where systems learn patterns directly from historical data to make predictions or classifications, rather than being explicitly programmed with fixed rules.

- **Supervised Learning:** Models learn from labeled examples to predict outcomes or categories (e.g., spam filters, fraud detection, or house price prediction).
- **Unsupervised Learning:** Models discover hidden patterns or groupings in unlabeled data (e.g., customer segmentation and anomaly detection).
- **Reinforcement Learning:** Models learn through trial and error by interacting with an environment and receiving rewards or penalties (e.g., game-playing bots and robotics).

## LLM (Large Language Model)

Large Language Models (LLMs) are next-token prediction engines. Instead of reading whole sentences like humans, they break text into tokens.

- **Tokens:** Roughly 1 token equals about ¾ of an English word (or 4 characters). Both your input prompt and the model's output are measured in tokens.
- **Context Window:** This is the model’s "short-term memory"—the maximum number of tokens it can process at one time (combining your prompt, chat history, and its reply). Once a conversation exceeds this limit, older information falls out of view unless summarized or retrieved externally.

## Gen-AI (Generative AI)

Generative AI (Gen-AI) is a branch of Machine Learning—built on deep neural networks—that creates brand-new content rather than just analyzing or labeling existing data.

- **Beyond Text:** While LLMs focus on language and code, Gen-AI spans multiple modalities, including images (e.g., Midjourney), audio, and video.
- **Prompt-Driven Creation:** Users guide the model with natural-language instructions, and the model generates original outputs based on patterns learned during training.
- **Passive by Default:** On its own, a generative model only responds to a prompt; it does not take real-world actions or verify outcomes outside its chat window.

## AI Agent

An AI Agent is an autonomous system that places an LLM at the center of a control loop, allowing it to reason, plan, use external tools, and take multi-step actions to accomplish a goal.

- **Reasoning & Planning:** Instead of giving a single one-shot reply, an agent breaks a complex objective into smaller steps and decides what to do next.
- **Tool Use:** Agents can connect to external APIs, databases, web browsers, or code interpreters to fetch live data and execute real-world tasks (like booking a flight or querying a database).
- **Memory & Feedback Loops:** Agents retain short-term and long-term context, observe the results of their actions, and adjust their strategy until the task is complete—often with human-in-the-loop approvals for high-stakes steps.


### Journey from GPT-2 to Current Chat Assistants

- **The Shift (2019–2022):** OpenAI’s GPT-2 (2019) showed coherent paragraph generation, and GPT-3 (2020) proved scaling up parameters unlocked strong few-shot learning. In late 2022, ChatGPT paired GPT-3.5 with instruction tuning and RLHF, turning raw LLMs into mainstream conversational assistants.
- **Closed (Proprietary) Models:** Frontier models like OpenAI's GPT series, Google's Gemini, and Anthropic's Claude are hosted behind APIs and apps. Their weights are private, offering top-tier reasoning and multimodal features with zero setup.
- **Open-Weight Models:** Releases like Meta's Llama, Google's Gemma, and Mistral publish their model weights publicly. Anyone can download, inspect, fine-tune, and run them on their own hardware for privacy and full control.