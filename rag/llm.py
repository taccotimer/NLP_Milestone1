import os

from openai import OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1")
MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
API_KEY = os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN") or "none"

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def chat(system, user, temperature=0.0, max_tokens=400):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()
