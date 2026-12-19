"""Optional local contract for a single moderation recommendation."""

import json
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

from model import predict

model = json.loads(
    Path(__file__).with_name("artifacts").joinpath("model.json").read_text()
)
app = FastAPI(title="Message moderation • offline example")


class Message(BaseModel):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)
    ]


@app.post("/score")
def score(message: Message):
    return predict(message.text, model)
