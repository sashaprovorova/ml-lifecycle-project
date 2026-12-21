import os
import mlflow
from app.llm import generate, build_prompt, LABELS

PROMPT_URI = "prompts:/clothing-fit-classifier/2"
MODEL = "qwen2.5:3b"

def trace_review(review_text):
    with mlflow.start_span(name="classify_review") as span:
        span.set_inputs({"review_text": review_text})
        span.set_attribute("prompt_uri", PROMPT_URI)

        with mlflow.start_span(name="load_prompt"):
            registered_prompt= mlflow.genai.load_prompt(PROMPT_URI)
            prompt=registered_prompt.format(review_text=review_text)

            if prompt!=build_prompt(review_text, "candidate"):
                raise RuntimeError("Registered prompt differs from local prompt")

        with mlflow.start_span(name="ollama_generate", span_type="LLM") as llm_span:
            llm_span.set_inputs({"model": MODEL})

            result=generate(prompt, MODEL)
            prediction=result["response"].strip().lower()

            llm_span.set_outputs({
                "prediction": prediction,
                "input_tokens": result.get("prompt_eval_count", 0),
                "output_tokens": result.get("eval_count", 0)
            })

            if prediction not in LABELS:
                raise RuntimeError(f"Unexpected model output: {prediction}")

        span.set_outputs({"prediction": prediction})
        trace_id = span.trace_id

    return prediction, trace_id


if __name__ == "__main__":
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "ml-lifecycle-project"))

    review = "The dress was too tight and I needed a larger size."
    prediction, trace_id = trace_review(review)

    mlflow.flush_trace_async_logging()

    print(f"Prediction: {prediction}")
    print(f"Trace ID: {trace_id}")