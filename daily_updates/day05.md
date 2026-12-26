# Day 5: Structured Output.

---
![Prompt templates](<images/Structured Output.png>)

**Structured Output** is a technique that forces an LLM to return its response in a strict, predefined data format—typically **JSON** validated against a schema (like a **Pydantic** model in Python)—instead of free-form conversational text.

## Why It Matters

By default, an LLM responds in unpredictable prose. Even if you explicitly instruct it in a prompt ("Return ONLY valid JSON, no markdown!"), it may still wrap the output in ` ```json ` blocks, add conversational filler, or rename keys—breaking downstream code.

Structured output solves this by guaranteeing:

- **Type Safety & Validation:** Fields are guaranteed to exist and match their expected types (`str`, `int`, `list[str]`, `bool`).
- **Zero Brittle Parsing:** No regex hacks or string splitting. You receive a ready-to-use Python object directly (e.g., `result.topic`, `result.cards`).
- **Seamless Integration:** Pass LLM outputs straight into databases, FastAPI responses, frontend components, or the next step in an AI workflow.

## How It Works Under the Hood

When you call `.with_structured_output(MySchema)` in LangChain:

1. **Schema Conversion:** Your Pydantic class (including field names, types, and `Field(description=...)` hints) is converted into a standard **JSON Schema**.
2. **Constrained Generation:** LangChain passes that schema to the model provider using native structured outputs / JSON mode (masking token probabilities so invalid JSON cannot be generated) or tool/function calling.
3. **Validation:** The raw JSON returned by the model is parsed back through Pydantic, returning a validated Python object—or raising a `ValidationError` if it fails validation.

## Example in Python (LangChain + Pydantic)

```python
## Below code is from schemas.py
from pydantic import BaseModel, Field
from studybuddy.llm import get_llm

class Flashcard(BaseModel):
    question: str = Field(description="A short question")
    answer: str = Field(description="A one-line answer")

class FlashcardSet(BaseModel):
    topic: str
    cards: list[Flashcard]

class QuizQuestion(BaseModel):
    question: str = Field(description="A short question")
    options: list[str] = Field(
        description="Four 1-2 word options including the answer in random order."
    )
    answer: str = Field(description="The exact text of the correct answer option")

class QuizQuestionSet(BaseModel):
    topic: str
    cards: list[QuizQuestion]

# intialize the card maker
card_maker = get_llm().with_structured_output(FlashcardSet)

def make_card(prompt):
    result = card_maker.invoke(prompt)

    for card in result.cards:
        print("Q:", card.question)
        print("A:", card.answer, "\n")

# intialize the card maker
quiz_maker = get_llm().with_structured_output(QuizQuestionSet)

def make_quiz(prompt):
    result_quiz = quiz_maker.invoke(prompt)

    for card in result_quiz.cards:
        print("Q:", card.question)
        for i, opt in enumerate(card.options, start=1):
            print(f"  {i}. {opt}")
        print("A:", card.answer, "\n")

make_card("Make 5 flashcards for prompt templates")
make_quiz("Make 5 quiz on structured output.")
```

## Output

```text
Q: What is a prompt template in the context of AI language models?
A: A reusable text pattern with placeholders that guides the model's output for specific tasks. 

Q: How do you denote a variable placeholder in a prompt template?
A: Commonly with double curly braces, e.g., {{variable}}. 

Q: Why include explicit instructions and examples in a prompt template?
A: They provide context and demonstrate the desired format, improving consistency and accuracy. 

Q: What is the difference between a zero‑shot and few‑shot prompt template?
A: Zero‑shot gives only the task description; few‑shot adds a few input‑output examples to illustrate the task. 

Q: Name two best practices for designing effective prompt templates.
A: Keep language clear and concise, and test/iterate the template with real inputs. 

Q: Which format is primarily used for hierarchical data exchange on the web?
  1. CSV
  2. JSON
  3. TXT
  4. HTML
A: JSON 

Q: What markup language is used to define data with tags and attributes?
  1. XML
  2. YAML
  3. INI
  4. CSV
A: XML 

Q: Which format is most human‑readable for configuration files?
  1. YAML
  2. PDF
  3. DOCX
  4. XLSX
A: YAML 

Q: Which delimiter separates fields in a CSV file?
  1. Tab
  2. Comma
  3. Pipe
  4. Semicolon
A: Comma 

Q: What is the typical file extension for JSON data?
  1.  .xml
  2.  .json
  3.  .csv
  4.  .yml
A:  .json 
```
