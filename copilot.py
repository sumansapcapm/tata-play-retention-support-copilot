import sqlite3
import json
import pandas as pd

from pydantic import (
    BaseModel
)

from rag import (
    build_vector_store,
    retrieve
)

from llm_client import call_llm


class RetentionBrief(
    BaseModel
):
    subscriber_id: str
    risk_band: str
    recommended_action: str
    policy_source: str


def build_brief(
        subscriber_id,
        probability,
        tenure,
        failed
):

    band = (
        "High"
        if probability >= 0.4
        else (
            "Medium"
            if probability >= 0.2
            else "Low"
        )
    )

    collection = (
        build_vector_store()
    )

    query = (
        f"retention offer for "
        f"{band} subscriber "
        f"{tenure} months "
        f"{failed} failed "
        f"recharges"
    )

    docs = retrieve(
        collection,
        query
    )

    context = ""

    for meta, doc in zip(
        docs["metadatas"][0],
        docs["documents"][0]
    ):
        context += (
            f"[{meta['source']}]\n"
            f"{doc}\n\n"
        )

    messages = [
        {
            "role": "system",
            "content":
            """
RETENTION BRIEF

Reply as JSON only.
Use only policy context.
"""
        },
        {
            "role": "user",
            "content":
            f"""
subscriber_id:{subscriber_id}
risk_band:{band}
tenure_months:{int(tenure)}
failed_recharges_6m:{int(failed)}

POLICY CONTEXT:
{context}
"""
        }
    ]

    reply = call_llm(messages)

    return (
        RetentionBrief
        .model_validate_json(
            reply
        )
    )