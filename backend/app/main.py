from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .collect import router as collect_router
from .inference import SignPredictor
from .translate import router as translate_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = SignPredictor()
        print("Model loaded.")
    except Exception as err:  # keep the API alive even if the model is missing
        app.state.predictor = None
        print(f"Model NOT loaded: {err}")
    yield


app = FastAPI(title="SignSetu API", version="0.5.0", lifespan=lifespan)

# Allow the React frontend (running on port 5173) to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(collect_router)
app.include_router(translate_router)


class PredictRequest(BaseModel):
    frames: list[list[list[list[float]]]]
    pose: list[list[list[float]]] | None = None   # (n, 3, 2): nose, left shoulder, right shoulder


@app.get("/")
def root():
    return {"message": "SignSetu API is running"}


@app.get("/health")
def health():
    predictor = app.state.predictor
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "model": predictor.name if predictor else None,
        "features": predictor.features if predictor else None,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        result = app.state.predictor.predict(req.frames, req.pose)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    if result is None:
        return {"label": None, "confidence": 0.0, "top3": []}
    return result
