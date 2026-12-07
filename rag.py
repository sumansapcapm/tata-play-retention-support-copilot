import re
import os
import pandas as pd

import chromadb

from chromadb.utils import (
    embedding_functions
)

from llm_client import call_llm


def chunk_text(
        text,
        size=400,
        overlap=60
):
    chunks = []

    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunks.append(
            text[
                start:
                start + size
            ]
        )

        start += step

    return chunks


def build_vector_store():

    ef = (
        embedding_functions
        .SentenceTransformerEmbeddingFunction(
            model_name=
            "all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    collection = (
        client.create_collection(
            "policies",
            metadata={
                "hnsw:space":
                "cosine"
            },
            embedding_function=ef
        )
    )

    idx = 0

    for file in os.listdir(
            "data/policies"
    ):

        text = open(
            f"data/policies/{file}"
        ).read()

        chunks = chunk_text(text)

        for c_id, chunk in enumerate(chunks):

            collection.add(
                ids=[
                    f"id_{idx}"
                ],
                documents=[
                    chunk
                ],
                metadatas=[
                    {
                        "source":
                        file,
                        "chunk":
                        c_id
                    }
                ]
            )

            idx += 1

    return collection


def retrieve(
        collection,
        query,
        k=3
):

    result = (
        collection.query(
            query_texts=[query],
            n_results=k
        )
    )

    return result