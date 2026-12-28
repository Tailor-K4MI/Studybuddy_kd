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

    return result
    # for card in result.cards:
    #     print("Q:", card.question)
    #     print("A:", card.answer, "\n")

# intialize the card maker
quiz_maker = get_llm().with_structured_output(QuizQuestionSet)

def make_quiz(prompt):
    result_quiz = quiz_maker.invoke(prompt)

    return result_quiz
    # for card in result_quiz.cards:
    #     print("Q:", card.question)
    #     for i, opt in enumerate(card.options, start=1):
    #         print(f"  {i}. {opt}")
    #     print("A:", card.answer, "\n")

# make_card("Make 5 flashcards for prompt templates")
# make_quiz("Make 5 quiz on structured output.")