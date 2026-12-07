import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


def llm_fn(prompt_value):

    messages = []

    for msg in prompt_value.to_messages():

        role = (
            "assistant"
            if msg.type == "ai"
            else (
                "user"
                if msg.type == "human"
                else "system"
            )
        )

        messages.append(
            {
                "role": role,
                "content": msg.content
            }
        )

    return call_llm(messages)


def build_few_shot():
    examples = pd.read_csv(
        "data/raw/few_shot_examples.csv"
    )

    text = ""

    for _, row in examples.iterrows():
        text += (
            f"Ticket: {row['text']}\n"
            f"Label: {row['label']}\n\n"
        )

    return text


def run_classification():

    tickets = pd.read_csv(
        "data/raw/tickets.csv"
    )

    tickets = tickets[
        tickets["text"] != "..."
    ]

    few_shot = build_few_shot()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""
TICKET CLASSIFIER

Possible labels:

billing
signal
plan_change
cancellation

Return only the label.

{few_shot}

only the label
"""
            ),
            ("human", "{ticket}")
        ]
    )

    chain = (
        prompt
        | llm_fn
        | StrOutputParser()
    )

    mock_llm.reset()

    pred = []

    for text in tickets["text"]:
        pred.append(
            chain.invoke(
                {"ticket": text}
            )
        )

    tickets["few_shot"] = pred

    tickets.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    return tickets