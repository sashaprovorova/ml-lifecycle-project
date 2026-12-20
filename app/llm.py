import os
from pathlib import Path
import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "60"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
LABELS = {"fit", "small", "large", "insufficient_information"}


def generate(prompt):
    response = httpx.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "seed": 42,
                "num_predict": 32
            }
        },
        timeout=OLLAMA_TIMEOUT
    )

    response.raise_for_status()
    return response.json()


def classify_review(review_text):
    if not review_text.strip() or len(review_text) > 2000:
        raise ValueError("Invalid review text")

    template = (ROOT / "prompts/baseline.txt").read_text(encoding="utf-8")
    prompt = template.format(review_text=review_text)
    result = generate(prompt)
    prediction = result["response"].strip().lower()

    if prediction not in LABELS:
        raise RuntimeError(f"Unexpected model output: {prediction}")

    return prediction