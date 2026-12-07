# Chen, in your browser

Play directly against the native Rust Chen engine across a wooden table in three
costumes and engine modes:

- **Prism (`rainbow`, default)** — pure-integer Sun Lens-Flare, Sword Fresnel BRDF, `4×4` Mirror-PU Radiance Cascade, and promotion bit-waves.
- **Classic (`hybrid`)** — 2-ply mate/reply safety screen followed by Tapered PVS.
- **Scholar (`serious`)** — Tapered evaluation with PVS, transposition table, and quiescence.

## Run locally

From the repository root:

```sh
cargo run --release --package chen-web --locked
```

Open **http://127.0.0.1:8787**. Pick a mode, side, turn time (`0.1s`, `0.5s`, or
`1s`), strength level (`Lv 1–20`), and optional Lichess opening book.

Each browser tab owns its game in `sessionStorage` and legally replays move history
server-side before searching. Up to six single-threaded search workers run
concurrently (`CHEN_WEB_WORKERS=1..6`) with an 8-job waiting queue and a `50–1000 ms`
per-move time cap. Set `CHEN_WEB_PORT` to override port `8787`.

## Verify

```sh
cargo build --release --package chen-web --locked
python3 web/smoke.py target/release/chen-web
node web/client-race-test.js
```

See [deployment.md](deployment.md) and [../deployment/README.md](../deployment/README.md)
for the public proxy setup at `https://iskamag.com/games/play-with-chen/`.
