# Window and converter

Build this directory with the pinned Rust toolchain and WebView2 installed. For a release, set `RUSTFLAGS` with one `--remap-path-prefix=<absolute directory>=/src` per checkout root, Cargo home and Windows profile, then run `cargo test --locked --release` and `cargo build --locked --release`.

On first launch the window writes `window.json` next to the game settings (`settings/config.json` beside the program, `%LOCALAPPDATA%\wt2dcs\config.json` if that folder is read-only, or `WT2DCS_CONFIG`). The window removes legacy converter commands from existing preferences. It runs the current executable with the single argument `serve` for each request. Start the executable without arguments to open the window.

Each child reads one UTF-8 JSON request from stdin, writes one JSON object per line to stdout, then exits. Send diagnostics to stderr. The window accepts progress until the final result or error.

| Operation | Request fields | Result |
| --- | --- | --- |
| `list` | `op` | Object mapping installed aircraft keys to nonempty lists of DCS unit folder names |
| `detect` | `op`, `path` (folder or ZIP) | Same mapping, restricted to compatible aircraft |
| `convert` | `op`, `path` (null for stock), `aircraft` (key), `name` | Path of the first staged livery folder |

Example messages from the converter

```json
{"result":{"mig15bis":["MiG-15bis"]}}
{"step":"paint","done":0.6}
{"result":"liveries/MiG-15bis/Snow"}
{"error":"conversion","details":"Missing input"}
```

Progress steps are `checking`, `download`, `models`, `align`, `project`, `paint`, `repair`, `save` and `done`. A `cpu` event tells the window to display the slower CPU fallback warning. An optional `seconds` field uses the previous run of this aircraft with the same thread count, repair and acceleration settings. Zero hides the estimate until a measurement is available.

During repair, the converter reports fractional progress through stock comparisons, view tiles, repainting and candidate decisions. A round with no accepted changes skips its remaining passes. Use the full fraction for the bar and round only its text.

A result may also include `image`, a small JPEG data URL. Sibling units use the same livery name. Only the window copies finished folders into Saved Games. For tests set `WT2DCS_CONFIG` and `WT2DCS_SAVED_GAMES` to disposable locations. `WT2DCS_FAKE=1` simulates conversion and uses an isolated demo destination while keeping real detection.

