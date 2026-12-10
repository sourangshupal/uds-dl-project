"""SageMaker inference contract around the existing FastAPI application."""
from fastapi import HTTPException
from summarizer.inference.api import app, summarize
from summarizer.inference.schemas import SummarizeRequest, SummarizeResponse


@app.api_route("/ping", methods=["GET", "POST"])
def ping():
    if getattr(app.state, "predictor", None) is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return {}


@app.post("/invocations", response_model=SummarizeResponse)
def invocations(request: SummarizeRequest):
    return summarize(request)
