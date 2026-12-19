from fastapi import APIRouter
from app.schemas.echo import EchoRequest, EchoResponse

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