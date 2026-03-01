# AlphaZero Connect 4

## What this is

A from-scratch AlphaZero implementation for Connect 4, written in Rust with zero external dependencies. It contains two things: a training pipeline and an engine. The training pipeline runs HOGWILD! parallel self-play to train a CNN via policy and value gradients. The engine reads a board position from stdin and outputs the best column.

## Files

- `src/main.rs` - everything: CNN definition, forward/backward pass, MCTS, self-play game loop, replay buffer, shared network wrapper, save/load, CLI entry point
- `tests/cli.rs` - integration tests: spawn the binary, check exit code and output
- `web/index.html` - browser UI
- `web/server.py` - stdlib HTTP server; manages player sessions, matchmaking queue, and game state; server-agnostic (no concept of human vs AI)
- `web/ai_client.py` - bot player; joins the queue like any other player and calls the engine for moves
- `Cargo.toml` - no external dependencies

Training writes to `out/` (created automatically):
- `out/net.bin` - trained weights (binary)
- `out/log.csv` - training log with columns: ploss, vloss

## Commands

Build:

```
cargo build --release
```

Test (68 unit + 3 integration, 100% coverage on src/main.rs):

```
cargo test
```

Train for N minutes:

```
./target/release/alphazero --minutes 60
./target/release/alphazero --minutes 60 --threads 190
```

Run engine (reads from stdin, writes to stdout):

```
./target/release/alphazero
./target/release/alphazero --sims 4096
```

Run UI (two terminals):

```
python web/server.py
python web/ai_client.py
```

## Engine protocol

Input: one line on stdin, 43 space-separated integers.

- First 42: board cells, row-major (row 0 col 0, row 0 col 1, ..., row 5 col 6)
- Last 1: current player (1 or -1)

Board encoding: 0 = empty, 1 = player 1, -1 = player 2.

Output: one integer on stdout, the column to play (0-6).

Example input for an empty board, player 1 to move:

```
0 0 0 0 0 0 0  0 0 0 0 0 0 0  0 0 0 0 0 0 0  0 0 0 0 0 0 0  0 0 0 0 0 0 0  0 0 0 0 0 0 0  1
```

## Sims flag

`--sims N` controls the number of MCTS simulations per move (affects engine mode only, not training). Higher = stronger but slower. Default: 2^12 = 4096.

The AI client uses 2^14 sims by default. Env vars: `SERVER`, `ENGINE`, `SIMS`, `POLL_SECS`.

If `out/net.bin` does not exist the engine falls back to a randomly-initialized network.

## Training details

- Resumes from `out/net.bin` if it exists, otherwise initializes a fresh network
- Checkpoints to `out/net.bin` every 30 minutes during training
- Appends to `out/log.csv` on each run
- Temperature is 1.0 for the first half of training (exploration), 0.1 for the second half (exploitation)
- Each thread independently plays games, collects experiences into its own replay buffer, and applies gradients directly to the shared network with no locking (HOGWILD!)
- Gradient updates happen after each game, GRADS_PER_GAME times, sampling randomly from the replay buffer
- Progress bar updates every 500ms showing elapsed time, total time, and game count

## Network architecture

Two convolutional layers followed by a dense hidden layer, then two heads (policy and value).

- Input: IN=84 features (board encoded as 2 planes x 6 rows x 7 cols, representing current player's pieces and opponent's pieces)
- Conv layer 1: CH=32 filters, 3x3 kernel, bias, ReLU
- Conv layer 2: CH=32 filters, 3x3 kernel, bias, ReLU
- Flatten: FLAT=1344 (CH \* 42)
- Dense hidden: H=128 units, bias, ReLU
- Policy head: OUT=7 outputs (one per column), softmax
- Value head: 1 output, tanh

All weights stored as f64. No batch norm, no residual connections.

## Constants

All defined at the top of `src/main.rs`.

| constant       | value     | meaning                                      |
| -------------- | --------- | -------------------------------------------- |
| CH             | 32        | conv channels                                |
| FLAT           | 1344      | CH \* 42, flattened conv output              |
| H              | 128       | hidden layer size                            |
| OUT            | 7         | policy outputs (one per column)              |
| IN             | 84        | input features (2 planes _ 6 _ 7)            |
| LR             | 0.001     | learning rate                                |
| REPLAY_CAP     | 5_000_000 | max experiences in replay buffer             |
| BATCH          | 512       | replay buffer minimum before training starts |
| GRADS_PER_GAME | 16        | gradient updates applied after each game     |
| THREADS        | 6         | default thread count for --threads flag      |
| C_PUCT         | 1.5       | MCTS exploration constant                    |
| N_SIM          | 256       | MCTS simulations per move during self-play   |

## Hyperparameters worth tuning

- N_SIM: more sims = stronger self-play data quality but no effect on training speed or power draw
- C_PUCT: controls exploration vs exploitation in MCTS tree search
- LR: learning rate; 0.001 is conservative
- GRADS_PER_GAME: how many gradient steps per game; more = faster learning but higher variance

Leave alone: CH, H, BATCH, REPLAY_CAP.

## THREADS and the thermal/power issue

This runs on a Ryzen 9 5900HX laptop. The CNN forward pass is heavily FPU-bound. With too many threads all running forward passes simultaneously, sustained power draw exceeds what the laptop's voltage regulators can supply, causing a hard system freeze with no kernel warning (the power is cut before the OS can log anything).

History:

- THREADS=16: hard freeze confirmed
- THREADS=8: hard freeze confirmed
- THREADS=6: current stable value

N_SIM does not affect sustained power draw. Each thread always runs fwd() at maximum rate regardless of N_SIM -- more sims per move just means longer games, not more FPU work per second.

If the machine freezes during training, reduce THREADS further (try 5, then 4).

## Code style

- No comments anywhere in production code, except the THREADS power budget comment
- Keep files as small as possible (golfed: minimal whitespace, one-liners where possible)
- cargo fmt is used to expand to standard Rust style when needed for readability
- Zero external dependencies
