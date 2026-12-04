import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from summarizer.config import load_config
from summarizer.inference.predictor import InvalidInput, Summarizer
from summarizer.inference.schemas import SummarizeRequest, SummarizeResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config(os.environ.get("INFERENCE_CONFIG", "configs/inference.yaml"))
    app.state.predictor = Summarizer(os.environ.get("MODEL_PATH", cfg["model_path"]), cfg["max_input_tokens"], cfg["max_new_tokens"], cfg["num_beams"])
    yield

app = FastAPI(title="News Summarizer", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest):
    try:
        return app.state.predictor.summarize(request.text)
    except InvalidInput as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def main():
    import uvicorn
    uvicorn.run("summarizer.inference.api:app", host="0.0.0.0", port=8000)
