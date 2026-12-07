import json
import pandas as pd
import mock_llm

from typing import Optional, Literal

from pydantic import (
    BaseModel,
    Field
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser
)

from llm_client import call_llm


class TicketRecord(BaseModel):

    subscriber_id: Optional[str]

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(
        ge=1,
        le=5
    )

    wants_refund: bool


parser = (
    PydanticOutputParser(
        pydantic_object=TicketRecord
    )
)


def extract_ticket(text):

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
TICKET EXTRACTOR

{fmt}
"""
            ),
            (
                "human",
                "{ticket}"
            )
        ]
    ).partial(
        fmt=parser.get_format_instructions()
    )

    messages = (
        prompt
        .invoke(
            {"ticket": text}
        )
        .to_messages()
    )

    msgs = [
        {
            "role": "system",
            "content":
            messages[0].content
        },
        {
            "role": "user",
            "content":
            messages[1].content
        }
    ]

    for attempt in range(3):

        try:

            reply = call_llm(msgs)

            parsed = (
                parser.parse(reply)
            )

            return (
                "success",
                attempt + 1,
                parsed
            )

        except Exception as e:

            msgs.append(
                {
                    "role":
                    "assistant",
                    "content":
                    reply
                }
            )

            msgs.append(
                {
                    "role":
                    "user",
                    "content":
                    f"VALIDATION ERROR: "
                    f"{str(e)}"
                }
            )

    return (
        "manual_review",
        3,
        None
    )


def run_extraction():

    tickets = pd.read_csv(
        "data/raw/tickets.csv"
    )

    mock_llm.reset()

    with open(
        "outputs/ticket_extractions.jsonl",
        "w"
    ) as f:

        for _, row in tickets.iterrows():

            status, attempts, data = (
                extract_ticket(
                    row["text"]
                )
            )

            rec = {
                "ticket_id":
                row["ticket_id"],

                "status":
                status,

                "attempts":
                attempts,

                "record":
                (
                    None
                    if data is None
                    else data.model_dump()
                )
            }

            f.write(
                json.dumps(rec)
                + "\n"
            )