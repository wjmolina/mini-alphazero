#!/usr/bin/env python3
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

SERVER = os.environ.get("SERVER", "http://127.0.0.1:8000")
ENGINE = os.environ.get("ENGINE", str(Path(__file__).resolve().parent.parent / "target/release/alphazero"))
SIMS = int(os.environ.get("SIMS", str(1 << 14)))
POLL = float(os.environ.get("POLL_SECS", "0.5"))


def post(path, payload):
    req = urllib.request.Request(
        SERVER + path,
        method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    req = urllib.request.Request(SERVER + path, method="GET")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def think(board, side):
    inp = " ".join(str(board[r][c]) for r in range(6) for c in range(7)) + f" {side}"
    result = subprocess.run(
        [ENGINE, "--sims", str(SIMS)],
        input=inp,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip())


def main():
    pid = post("/connect", {})["player_id"]
    st = post("/join", {"player_id": pid})

    while True:
        if st.get("status") != "matched":
            time.sleep(POLL)
            st = get(f"/state?player_id={pid}")
            continue

        if st.get("over"):
            st = post("/join", {"player_id": pid})
            continue

        if st.get("turn") == st.get("side"):
            col = think(st["board"], st["side"])
            st = post("/play", {"player_id": pid, "col": col})
        else:
            time.sleep(POLL)
            st = get(f"/state?player_id={pid}")


if __name__ == "__main__":
    main()
