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
LABEL_TO_V3 = {
    "fit": "correct_fit",
    "small": "clothing_too_small",
    "large": "clothing_too_large",
    "insufficient_information": "insufficient_information"
}
V3_TO_LABEL = {value: key for key, value in LABEL_TO_V3.items()}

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

def load_examples(prompt_version="candidate"):
    path=ROOT/"prompts/examples.jsonl"

    with open(path, encoding="utf-8") as file:
        examples=[json.loads(line) for line in file if line.strip()]

    if prompt_version=="candidate_v3":
        for example in examples:
            example["expected_label"]=LABEL_TO_V3[example["expected_label"]]

    return "\n\n".join(f"Review: {example['review_text']}\n" f"Category: {example['expected_label']}" for example in examples)

def build_prompt(review_text, prompt_version):
    if prompt_version not in {"baseline", "candidate", "candidate_v2",  "candidate_v3"}:
        raise ValueError("Unknown prompt version")

    template=(ROOT / f"prompts/{prompt_version}.txt").read_text(encoding="utf-8")

    if prompt_version in {"candidate", "candidate_v2", "candidate_v3"}:
        return template.format(examples=load_examples(prompt_version), review_text=review_text)

    return template.format(review_text=review_text)


def classify_review_with_metadata(review_text, prompt_version="baseline", model=OLLAMA_MODEL):
    if not review_text.strip() or len(review_text) > 2000:
        raise ValueError("Invalid review text")
    prompt = build_prompt(review_text, prompt_version)
    result = generate(prompt, model)
    prediction = result["response"].strip().lower()

    if prompt_version == "candidate_v3":
        if prediction not in V3_TO_LABEL:
            raise RuntimeError(f"Unexpected model output: {prediction}")
        prediction = V3_TO_LABEL[prediction]

    if prediction not in LABELS:
        raise RuntimeError(f"Unexpected model output: {prediction}")

    return prediction, {
        "prompt_tokens": result.get("prompt_eval_count"),
        "completion_tokens": result.get("eval_count")}

def classify_review(review_text, prompt_version="baseline", model=OLLAMA_MODEL):
    prediction, _=classify_review_with_metadata(review_text, prompt_version, model)
    return prediction