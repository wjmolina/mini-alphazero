import os
import random
import subprocess

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.environ.get("ENGINE", os.path.join(ROOT, "target/release/alphazero"))

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Position(BaseModel):
    board: list[list[int]]
    player: int


@app.post("/move")
def move(pos: Position):
    b, pl = pos.board, pos.player
    if len(b) != 6 or any(len(r) != 7 for r in b):
        raise HTTPException(400, "board must be 6x7")
    if any(c not in {-1, 0, 1} for r in b for c in r):
        raise HTTPException(400, "cell values must be -1, 0, or 1")
    if pl not in {-1, 1}:
        raise HTTPException(400, "player must be 1 or -1")
    if all(b[0][c] != 0 for c in range(7)):
        raise HTTPException(400, "no legal moves")
    inp = " ".join(str(b[r][c]) for r in range(6) for c in range(7)) + f" {pl}"
    result = subprocess.run(
        [ENGINE, "--sims", str(1 << 14)],
        input=inp,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    try:
        col = int(result.stdout.strip())
    except ValueError:
        col = random.choice([c for c in range(7) if b[0][c] == 0])
    for r in range(5, -1, -1):
        if b[r][col] == 0:
            b[r][col] = pl
            break
    return {"board": b, "player": -pl, "column": col}
