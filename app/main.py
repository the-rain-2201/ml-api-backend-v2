from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="ML API Backend v2",
    description="Phase 1: FastAPI fundamentals",
    version="0.1.0",
)


# --- Pydantic model: defines the SHAPE of data we expect in a request body ---
class EchoRequest(BaseModel):
    text: str


# --- GET endpoint: no body, just returns data ---
@app.get("/")
def read_root():
    return {"message": "ML API Backend v2 is running"}


# --- GET with a PATH parameter: /greet/Darain -> {"greeting": "Hello, Darain"} ---
@app.get("/greet/{name}")
def greet(name: str):
    return {"greeting": f"Hello, {name}"}


# --- GET with a QUERY parameter: /search?q=sentiment -> {"query": "sentiment"} ---
@app.get("/search")
def search(q: str = ""):
    return {"query": q}


# --- POST endpoint: receives a JSON body, Pydantic validates it automatically ---
@app.post("/echo")
def echo(payload: EchoRequest):
    return {"you_sent": payload.text, "length": len(payload.text)}