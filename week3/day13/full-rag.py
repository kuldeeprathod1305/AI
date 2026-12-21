import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY not found in environment variables. Please set it in your .env file.")
client = Groq(api_key=my_api_key)

groqmodel = "openai/gpt-oss-20b"

documents = [
    "Machine learning is a subset of artificial intelligence that focuses on building systems that can learn from and make decisions based on data. It involves training algorithms to recognize patterns and make predictions or decisions without being explicitly programmed to perform the task.",
    "ai is a broader concept that encompasses the development of intelligent machines capable of performing tasks that typically require human intelligence, such as problem-solving, reasoning, and understanding natural language. Machine learning is one of the key techniques used to achieve AI."
]

document_embedding = model.encode(documents)

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def retrieve(query_emebedding):
    scores = []
    for i, doc_emb in enumerate(document_embedding):
        sim_score = cosine_similarity(query_emebedding, doc_emb)
        scores.append((sim_score, documents[i]))
    scores.sort(reverse=True)
    return scores[0]

def ask_llm(question, context) -> str:
    sys_prompt = f"""Answer in one line. and answer only based on this context do not hallucinate. If the answer is not in the context, say 'I don't know'. Context: {context}"""
    system_message = {
        "role": "system",
        "content": sys_prompt,
    }
    user_message = {
        "role": "user",
        "content": question,
    }

    messages = [system_message, user_message]
    response = client.chat.completions.create(
        model=groqmodel,  # Fixed: pass the Groq model string, not the SentenceTransformer object
        messages=messages,
    )
    return response.choices[0].message.content


query = "What is the difference between machine learning and AI?"
query_embedding = model.encode(query)
score, context = retrieve(query_embedding)  # Fixed: retrieve context before calling ask_llm
answer = ask_llm(query, context)
print(answer)