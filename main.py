from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("AIPIPE_TOKEN"),
    base_url="https://aipipe.org/openai/v1"
)

app = FastAPI()

class RankRequest(BaseModel):
    query_id: str
    query: str
    candidates: list[str]

@app.post("/rank")
def rank(request: RankRequest):

    texts = [request.query] + request.candidates

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )

    embeddings = [item.embedding for item in response.data]

    query_embedding = np.array(embeddings[0])

    candidate_embeddings = [
        np.array(e)
        for e in embeddings[1:]
    ]

    similarities = []

    for i, emb in enumerate(candidate_embeddings):

        similarity = np.dot(query_embedding, emb) / (
            np.linalg.norm(query_embedding) *
            np.linalg.norm(emb)
        )

        similarities.append((i, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top3 = [i for i, _ in similarities[:3]]

    return {
        "ranking": top3
    }
