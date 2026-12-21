import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"

knowledge_base_path ={
    "age": "25",
    "network": "LinkedIn, GitHub, Twitter"
}

def retrieve_info(question):
    question=question.lower()
    if "age" in question:
        return knowledge_base_path["age"]
    
def ask_llm(question: str) -> str:
    context = retrieve_info(question)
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
        model=model,
        messages=messages,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    question = "What is pratush's network?"
    answer = ask_llm(question)
    print(answer)

