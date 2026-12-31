from fastapi import APIRouter, HTTPException

from app.schemas.echo import EchoRequest, EchoResponse
from app.schemas.prediction import PredictRequest, PredictResponse
from app.services.model_service import model_service

router = APIRouter()


@router.get("/")
def read_root():
    return {"message": "ML API Backend v2 is running"}


@router.get("/greet/{name}")
def greet(name: str):
    return {"greeting": f"Hello, {name}"}


@router.get("/search")
def search(q: str = ""):
    return {"query": q}


@router.post("/echo", response_model=EchoResponse)
def echo(payload: EchoRequest):
    return EchoResponse(you_sent=payload.text, length=len(payload.text))


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text cannot be empty or whitespace only")

    result = model_service.predict(text)
    return PredictResponse(**result)