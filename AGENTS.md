# Agent notes

## GPU and model lock

Only one model fits in GPU memory. Every `gall` command that loads the
model takes `/tmp/gall.lock` and waits for it. The server holds the lock
only while a model is loaded, so `--idle-unload` lets it take turns with
other runs. Run other GPU programs, such as `scratch/refdump`, through
`lockf /tmp/gall.lock`.

For HTTP work, use `gall serve "$(gall model)" --dummy` (no GPU) and
`tools/smoke.py`. Load the model only for the last check. Before a
measurement, ask other sessions on the machine to keep off the GPU.

## Commits

- Make one commit for each change. A fix and an unrelated fix are two
  commits.
- Write a one-line message: the area, a colon, and what changed, in
  lowercase. Example: `snap: skip a snapshot longer than the context`.
- Put measurements and test results in the docs, not in the message.

## File ownership

Parallel agents divide the work by area. Two agents do not edit one file.

| Area | Files |
| --- | --- |
| Engine and server | `src/` |
| Menu bar app (Swift) | `mac/Package.swift`, `mac/Sources/Gall/*.swift` |
| Bundle and release | `mac/build`, `mac/send`, `mac/test`, `mac/Info.plist`, `mac/gall.entitlements`, `.gitignore` |
| Documentation | `README.md`, `AGENTS.md`, `docs/`, `tools/README.md` |

## Development

```sh
cargo build --release
cargo test
python3 tools/smoke.py target/release/gall "$(gall model)"
target/release/gall check "$(gall model)" ref/short -n 64
swift build -c release --package-path mac && mac/test
```

`mac/test` runs the Telegram bridge against stubs in a temporary home.
`tools/memory.py` measures the server footprint in each phase. `tools/calls.py`
times tool calls with long arguments. The `ref/`
directory holds reference dumps from the llama.cpp build in `llama/`; see
[reference tools](tools/README.md). The header of `src/main.rs` lists the
other commands.

## Repository layout

- `src/gguf.rs`, `gpu.rs`, `alloc.rs`: GGUF memory mapping, the Metal
  host, and the allocator that unmaps large buffers when they drop.
- `src/mv.*`, `grids.metal`, `mvtest.rs`: Matrix-vector kernels for the 12
  weight formats, and their test.
- `src/model.rs`, `ops.metal`: Single-token decode, key-value (KV) cache
  rings, and rollback.
- `src/pf*`: Batched prefill.
- `src/tok.rs`, `serve.rs`, `snap.rs`, `up.rs`: Tokenizer, chat template,
  server, prefix snapshots, and server lifecycle commands.
- `src/vis.*`: Image decoding (ImageIO) and the vision encoder.
- `src/dr*`: The dspark drafter (mainline llama.cpp layout) and its batched
  verification.
- `mac/`: The menu bar app, the Telegram bridge (`Bridge.swift`), and
  `mac/build`.
- `tools/`: Reference dumps, the HTTP smoke test, and the memory
  measurement.
- `llama/`: The patched llama.cpp reference build (`llama/build`).

## App

Gall is for a person at their own Mac. The app runs as the user, with no
root and no daemons. It runs its bundled `gall` (`up`, `down`, `model`)
and reads `/health`; it adds no commands to the CLI. Server use (always
on, no login) belongs in a separate script that runs `gall up`.

Server state is in `~/.cache/gall`: `serve.pid`, `serve.log`, `key`, and
the bridge queues in `bridge/`. The app runs `up` again when the server
stops with `panicked` in its log.

`mac/build` makes `target/Gall.app` and `target/Gall.dmg`, with the
version from `Cargo.toml`. See [releasing](docs/RELEASE.md) for signing.
The comments in `Gall.swift` and `Bridge.swift` describe the sleep, wake
and bridge mechanisms. Keep that detail there, not in this file.

## Measurements

The [engine notes](docs/ENGINE.md) and [drafter notes](docs/DRAFT.md) hold
the measurements and implementation notes. [Limits](docs/LIMITS.md) holds
the performance limit model and the open work. Keep them current, and keep
the README figures in agreement with them.
