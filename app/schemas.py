from pydantic import BaseModel, Field, field_validator

class PredictRequest(BaseModel):
    review_text: str = Field(min_length=1, max_length=2000, strict=True)

    @field_validator("review_text")
    @classmethod
    def validate_review(cls, value):
        if not value.strip():
            raise ValueError("Review text cannot be empty")
        return value

class PredictResponse(BaseModel):
    request_id: str
    prediction: str
    model: str
    prompt_version: str
    app_version: str
    mode: str
    release_status: str
    latency_seconds: float