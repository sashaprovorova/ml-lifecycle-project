import os
import time
from uuid import uuid4
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.schemas import PredictRequest, PredictResponse
from app.llm import classify_review_with_metadata, OLLAMA_MODEL, OLLAMA_BASE_URL
import json
import logging
from datetime import datetime, timezone


APP_MODE = os.getenv("APP_MODE", "production")
APP_VERSION = os.getenv("APP_VERSION", "0.1.0")
PROMPT_VERSION = os.getenv("APP_PROMPT_VERSION", "candidate_v3")
logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Clothing Fit Analysis API", version=APP_VERSION)

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id=str(uuid4())
    start=time.perf_counter()
    status_code=500

    try:
        response=await call_next(request)
        status_code=response.status_code
        response.headers["X-Request-ID"]=request.state.request_id
        return response

    finally:
        latency=time.perf_counter()-start
        route=request.scope.get("route")

        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request.state.request_id,
            "method": request.method,
            "endpoint": getattr(route, "path", "unknown"),
            "status_code": status_code,
            "latency_seconds": round(latency, 3),
            "app_version": APP_VERSION,
            "model": OLLAMA_MODEL,
            "prompt_version": PROMPT_VERSION,
            "mode": APP_MODE,
            "release_status": "blocked",
            "review_length": getattr(request.state, "review_length", None),
            "prediction": getattr(request.state, "prediction", None),
            "prompt_tokens": getattr(request.state, "prompt_tokens", None),
            "completion_tokens": getattr(request.state, "completion_tokens", None),
        }

        logger.info(json.dumps(log_data))

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request data", "request_id": request.state.request_id}
    )


def ensure_demo_mode():
    if APP_MODE != "demo":
        raise HTTPException(status_code=503, detail="No approved production release available")


@app.get("/health")
def health():
    ensure_demo_mode()

    try:
        response=httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        models=response.json()["models"]

        if not any(item["name"] == OLLAMA_MODEL for item in models):
            raise HTTPException(status_code=503, detail="Configured model is unavailable")

    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Ollama is unavailable")

    return {"status": "ok", "mode": APP_MODE, "release_status": "blocked"}


@app.get("/version")
def version():
    return {
        "app_version": APP_VERSION,
        "model": OLLAMA_MODEL,
        "prompt_version": PROMPT_VERSION,
        "mode": APP_MODE,
        "release_status": "blocked"}


@app.post("/predict", response_model=PredictResponse)
def predict(data: PredictRequest, request: Request):
    request.state.review_length = len(data.review_text)
    ensure_demo_mode()

    start = time.perf_counter()

    try:
        prediction, usage=classify_review_with_metadata(data.review_text, PROMPT_VERSION, OLLAMA_MODEL)
        request.state.prediction=prediction
        request.state.prompt_tokens=usage["prompt_tokens"]
        request.state.completion_tokens=usage["completion_tokens"]

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Model inference timed out")

    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Ollama is unavailable")

    except RuntimeError:
        raise HTTPException(status_code=502, detail="Unexpected model output")

    latency = time.perf_counter() - start

    return PredictResponse(
        request_id=request.state.request_id,
        prediction=prediction,
        model=OLLAMA_MODEL,
        prompt_version=PROMPT_VERSION,
        app_version=APP_VERSION,
        mode=APP_MODE,
        release_status="blocked",
        latency_seconds=round(latency, 3)
    )


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("APP_HOST", "127.0.0.1"), port=int(os.getenv("APP_PORT", "8000")), access_log=False)