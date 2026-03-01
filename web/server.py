#!/usr/bin/env python3
import json
import os
import random
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

WEB_DIR = Path(__file__).resolve().parent
INDEX_PATH = WEB_DIR / "index.html"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

ROWS, COLS = 6, 7
E, P1, P2 = 0, 1, -1
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
PLAYER_TTL_SECS = 3600

PLAYERS = {}
GAMES = {}
QUEUE = deque()


def now():
    return time.time()


def touch(player_id):
    if player_id in PLAYERS:
        PLAYERS[player_id]["last_seen"] = now()


def prune_waiting_players():
    cutoff = now() - PLAYER_TTL_SECS
    fresh = deque()
    seen = set()
    for pid in QUEUE:
        if pid in seen:
            continue
        seen.add(pid)
        p = PLAYERS.get(pid)
        if not p:
            continue
        if p["game_id"] is not None:
            continue
        if p["last_seen"] < cutoff:
            del PLAYERS[pid]
            continue
        fresh.append(pid)
    QUEUE.clear()
    QUEUE.extend(fresh)


def empty_game(p1_id, p2_id):
    return {
        "board": [[E] * COLS for _ in range(ROWS)],
        "turn": P1,
        "over": False,
        "win_cells": None,
        "last_move": None,
        "players": {str(P1): p1_id, str(P2): p2_id},
    }


def find_win(board, row, col, side):
    for dr, dc in DIRS:
        cells = [(row, col)]
        for k in range(1, 4):
            r, c = row + dr * k, col + dc * k
            if not (0 <= r < ROWS and 0 <= c < COLS) or board[r][c] != side:
                break
            cells.append((r, c))
        for k in range(1, 4):
            r, c = row - dr * k, col - dc * k
            if not (0 <= r < ROWS and 0 <= c < COLS) or board[r][c] != side:
                break
            cells.insert(0, (r, c))
        if len(cells) >= 4:
            return [[r, c] for r, c in cells]
    return None


def apply_move(game, col, side):
    if game["over"]:
        return False
    if not (0 <= col < COLS):
        return False
    board = game["board"]
    row = next((r for r in range(ROWS - 1, -1, -1) if board[r][col] == E), None)
    if row is None:
        return False
    board[row][col] = side
    game["last_move"] = [row, col]
    win = find_win(board, row, col, side)
    if win:
        game["over"] = True
        game["win_cells"] = win
    elif all(board[0][c] != E for c in range(COLS)):
        game["over"] = True
        game["win_cells"] = []
    else:
        game["turn"] = P2 if side == P1 else P1
    return True


def player_state(player_id):
    p = PLAYERS[player_id]
    gid = p["game_id"]
    if gid is None:
        return {"status": "waiting", "player_id": player_id}
    g = GAMES.get(gid)
    if g is None:
        p["game_id"] = None
        p["side"] = None
        return {"status": "waiting", "player_id": player_id}
    return {
        "status": "matched",
        "player_id": player_id,
        "game_id": gid,
        "side": p["side"],
        "board": g["board"],
        "turn": g["turn"],
        "over": g["over"],
        "win_cells": g["win_cells"],
        "last_move": g["last_move"],
    }


def ensure_player(player_id):
    if player_id and player_id in PLAYERS:
        touch(player_id)
        return player_id
    pid = uuid4().hex
    PLAYERS[pid] = {"game_id": None, "side": None, "last_seen": now()}
    return pid


def maybe_match(player_id):
    p = PLAYERS[player_id]
    if p["game_id"] is not None:
        return
    prune_waiting_players()
    opponent = None
    while QUEUE:
        cand = QUEUE.popleft()
        if cand == player_id:
            continue
        cp = PLAYERS.get(cand)
        if not cp or cp["game_id"] is not None:
            continue
        opponent = cand
        break
    if opponent is None:
        QUEUE.append(player_id)
        return
    a, b = (opponent, player_id) if random.getrandbits(1) else (player_id, opponent)
    gid = uuid4().hex
    GAMES[gid] = empty_game(a, b)
    PLAYERS[a]["game_id"] = gid
    PLAYERS[a]["side"] = P1
    PLAYERS[b]["game_id"] = gid
    PLAYERS[b]["side"] = P2


def restart_player(player_id):
    p = PLAYERS[player_id]
    gid = p["game_id"]
    if gid is None:
        maybe_match(player_id)
        return
    g = GAMES.pop(gid, None)
    participants = list(g["players"].values()) if g else [player_id]
    for pid in participants:
        q = PLAYERS.get(pid)
        if not q or q["game_id"] != gid:
            continue
        q["game_id"] = None
        q["side"] = None
        if pid not in QUEUE:
            QUEUE.append(pid)
    maybe_match(player_id)


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, path):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html(INDEX_PATH)
            return
        if parsed.path == "/state":
            q = parse_qs(parsed.query)
            pid = (q.get("player_id") or [None])[0]
            if not pid or pid not in PLAYERS:
                self._send_json(404, {"error": "player not found"})
                return
            touch(pid)
            self._send_json(200, player_state(pid))
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/connect":
            payload = self._read_json()
            pid = ensure_player(payload.get("player_id"))
            self._send_json(200, {"player_id": pid})
            return

        if parsed.path == "/join":
            payload = self._read_json()
            pid = payload.get("player_id")
            if not pid or pid not in PLAYERS:
                self._send_json(404, {"error": "player not found"})
                return
            touch(pid)
            maybe_match(pid)
            self._send_json(200, player_state(pid))
            return

        if parsed.path == "/restart":
            payload = self._read_json()
            pid = payload.get("player_id")
            if not pid or pid not in PLAYERS:
                self._send_json(404, {"error": "player not found"})
                return
            touch(pid)
            restart_player(pid)
            self._send_json(200, player_state(pid))
            return

        if parsed.path == "/play":
            payload = self._read_json()
            pid = payload.get("player_id")
            if not pid or pid not in PLAYERS:
                self._send_json(404, {"error": "player not found"})
                return
            touch(pid)
            p = PLAYERS[pid]
            gid = p["game_id"]
            if gid is None:
                self._send_json(409, {"error": "player not matched"})
                return
            g = GAMES[gid]
            if g["over"]:
                self._send_json(200, player_state(pid))
                return
            side = p["side"]
            if g["turn"] != side:
                self._send_json(409, {"error": "not your turn"})
                return
            try:
                col = int(payload["col"])
            except Exception:
                self._send_json(400, {"error": "invalid payload"})
                return
            if not apply_move(g, col, side):
                self._send_json(400, {"error": "illegal move"})
                return
            self._send_json(200, player_state(pid))
            return

        self.send_error(404)

    def log_message(self, fmt, *args):
        return


def main():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"missing frontend: {INDEX_PATH}")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
