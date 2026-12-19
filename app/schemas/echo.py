from pydantic import BaseModel


class EchoRequest(BaseModel):
    text: str


class EchoResponse(BaseModel):
    you_sent: str
    length: int