import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

COLLECTION_NAME = "KNOWLEDGE"
EMBEDDING_SIZE = 384


def search(client, model, collection_name, query, top_k=3):
    query_vector = model.encode([query], normalize_embeddings=True)[0].tolist()

    # query_points is available in newer qdrant-client releases.
    # The fallback supports older releases that only provide search().
    try:
        return client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        ).points
    except AttributeError:
        return client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )


def ask_llm(question, context):
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to a .env file or your environment."
        )

    groq_client = Groq(api_key=GROQ_API_KEY)
    prompt = f"""
Answer the question using only the information provided below.

Context:
{context}

Question:
{question}

If the answer is not present in the context, say:
"I don't know based on the provided context."
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


def main():
    knowledge_file = Path(__file__).resolve().parent / "knowledge.txt"
    if not knowledge_file.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {knowledge_file}. "
            "Create it with one document or sentence per line."
        )

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    print(f"Connected to Qdrant at {QDRANT_URL}")

    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists; recreating it.")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE),
    )

    with knowledge_file.open("r", encoding="utf-8") as f:
        documents = [line.strip() for line in f if line.strip()]

    if not documents:
        raise ValueError(f"Knowledge file is empty: {knowledge_file}")

    print(f"Loaded {len(documents)} documents from {knowledge_file.name}")

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Embedding documents...")
    embeddings = model.encode(documents, normalize_embeddings=True)

    print(f"Generated {len(embeddings)} embeddings.")
    print("Embedding size:", len(embeddings[0]))

    points = [
        PointStruct(
            id=i + 1,
            vector=embedding.tolist(),
            payload={"text": document},
        )
        for i, (embedding, document) in enumerate(zip(embeddings, documents))
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Inserted {len(points)} points into collection '{COLLECTION_NAME}'.")

    question = "How many vacation days do I get?"
    results = search(client, model, COLLECTION_NAME, question, top_k=3)

    print("Search results:")
    for result in results:
        print(f"ID: {result.id}, Score: {result.score}, Text: {result.payload['text']}")
        print("--------------------------------------------------")

    context = "\n".join(result.payload["text"] for result in results)
    answer = ask_llm(question, context)

    print("\nAnswer from LLM:")
    print(answer)


if __name__ == "__main__":
    main()