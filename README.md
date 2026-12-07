<p align="center"><img src="assets/chen.svg" width="720" alt="Chen, a two-tailed chess catgirl" /></p>

# Chen

A self-contained Rust chess engine and playable browser app. The core engine has
zero runtime dependencies and defaults to **Rainbow (`Prism`)** — a pure-integer
optical/physical evaluator (Sun Lens-Flare, Sword Fresnel BRDF, `4×4` Mirror-PU
Radiance Cascade, `u64` promotion bit-waves, and `F_4093` Grassmann defender
overloading) with zero piece-square tables, zero named heuristics, and zero floats.

Two classical siblings sit alongside it:
- **Prism (`rainbow`, default)** — Rainbow Radiance evaluator + PVS/TT + sound CDCL mate/capture clauses.
- **Classic (`hybrid`)** — fast 2-ply mate/reply safety screen + Tapered PVS.
- **Scholar (`serious`)** — Tapered evaluation with PVS, transposition table, and quiescence.

An optional opening book built from the public-domain Lichess `chess-openings`
dataset is fetched at build time; see [docs/OPENING_BOOK.md](docs/OPENING_BOOK.md).

## Build & Run

Requires Rust (edition 2024):

```sh
cargo build --release --locked
./target/release/chen
```

Run as a UCI engine:

```text
uci
isready
position startpos moves e2e4 e7e5
go depth 6
```

Run the playable browser app (workspace member `chen-web`):

```sh
cargo run --release --package chen-web --locked
```

Then open **http://127.0.0.1:8787** (public deployment: `https://iskamag.com/games/play-with-chen/`).

## Layout

- `src/` — core chess rules (`core`, `attacks`), evaluators (`rainbow/`, `eval`), search (`search`, `hybrid`, `tt`, `backend`), opening book (`opening`), strength limits (`strength`), and UCI/bench CLI (`main`).
- `web/` — zero-framework HTTP/JSON server (`main`, `game`, `notation`) and handcrafted SVG/CSS browser UI (`static/`).
- `deployment/` — OpenRC user services, nginx reverse-proxy snippet, and aggregate traffic monitor.
- `tests/` — perft, rules, evaluator, search, Rainbow/Grassmann, and UCI integration tests.

## Checks

```sh
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo test --release --workspace --locked
cargo build --release --package chen-web --locked
python3 web/smoke.py target/release/chen-web
node web/client-race-test.js
python3 deployment/test_traffic.py
```

## License

MIT ([LICENSE](LICENSE)). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
