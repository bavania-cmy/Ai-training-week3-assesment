from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import pipeline

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load saved DistilBERT model once at startup
    ml_models["classifier"] = pipeline(
        "text-classification",
        model="./saved_distilbert_task4",
        tokenizer="./saved_distilbert_task4",
    )
    yield
    ml_models.clear()

app = FastAPI(
    title="Customer Feedback Classifier API",
    version="1.0.0",
    lifespan=lifespan,
)

class FeedbackRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Customer feedback text")

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty or whitespace only.")
        return cleaned

class PredictionResponse(BaseModel):
    label: str
    confidence: float

@app.post("/predict", response_model=PredictionResponse)
def predict(request: FeedbackRequest):
    result = ml_models["classifier"](request.text)[0]
    return PredictionResponse(
        label=result["label"],
        confidence=round(float(result["score"]), 4),
    )