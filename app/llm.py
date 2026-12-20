import os
from pathlib import Path
import httpx
from dotenv import load_dotenv
import json

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "60"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
SEED = 42
NUM_PREDICT = 32
LABELS = {"fit", "small", "large", "insufficient_information"}



def generate(prompt, model=OLLAMA_MODEL):
    response = httpx.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "seed": SEED,
                "num_predict": NUM_PREDICT
            }
        },
        timeout=OLLAMA_TIMEOUT
    )

    response.raise_for_status()
    return response.json()

def load_examples():
    path=ROOT / "prompts/examples.jsonl"

    with open(path, encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]

    return "\n\n".join(
        f"Review: {example['review_text']}\n"
        f"Category: {example['expected_label']}"
        for example in examples)

def build_prompt(review_text, prompt_version):
    if prompt_version not in {"baseline", "candidate", "candidate_v2"}:
        raise ValueError("Unknown prompt version")

    template=(ROOT / f"prompts/{prompt_version}.txt").read_text(encoding="utf-8")

    if prompt_version in {"candidate", "candidate_v2"}:
        return template.format(examples=load_examples(), review_text=review_text)

    return template.format(review_text=review_text)


def classify_review(review_text, prompt_version="baseline", model=OLLAMA_MODEL):
    if not review_text.strip() or len(review_text) > 2000:
        raise ValueError("Invalid review text")
    prompt = build_prompt(review_text, prompt_version)
    result = generate(prompt, model)
    prediction = result["response"].strip().lower()

    if prediction not in LABELS:
        raise RuntimeError(f"Unexpected model output: {prediction}")

    return prediction