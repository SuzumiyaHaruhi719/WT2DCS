# Local game readers

Run from `rust` with `WT_GAME` and `DCS_GAME` set to the two installation roots. `DCS_MODS` optionally points to the directory containing aircraft mods. Set `RAYON_NUM_THREADS` to the thread budget. Keep the games and updaters closed while the files are mapped. All commands take an optional output directory as their last argument. They default to the current directory and replace generated files of the same name.

```text
cargo run --release -p wt2dcs -- model f_86f35 out
cargo run --release -p wt2dcs -- aircraft f86f out
cargo run --release -p wt2dcs -- targets f86f out
cargo run --release -p wt2dcs -- texture f_14b_c out
cargo run --release -p wt2dcs -- detect skin.zip out
```

* `model` writes indexed WT vertices and faces as NPZ plus a material library. `wt_read::units` returns the installed model index. `Model::into_mesh` expands faces in WT export coordinates. Fit still has to put them in DCS coordinates.
* `aircraft` writes the at-rest triangle soup as NPZ plus the material inventory and pass counts in `<key>_inv.json`. Angles and positions use double precision during parsing. Output coordinates use the shared mesh's single precision. CPU visibility uses four origins per direction. The direction sets and visibility thresholds are in `dcs-read/src/visibility.rs`.
* `targets` writes a JSON texture plan, including stock file or ZIP member references, livery overrides, number materials and decal channels. Call `Source::read` for one stock picture. The frame table includes optional fields, unit aliases, WT candidates, drops and nudges.
* `texture` writes the highest readable level as RGBA PNG. The JSON index is validated against the sorted pack paths, lengths and modification timestamps. Keep the cache in a writable output directory outside the installations.
* `detect` accepts a folder or ZIP. It writes `detect.json` with matching units, `files.json` with replacement rules and relative filenames, and an RGB PNG per readable nonempty rule. A bad picture is reported in `decode_errors.json`. When all replacement images fail, the command exits with an error. ZIP entries are extracted under an owned temporary directory. Image paths in rules must resolve to existing files alongside the block.

## Comparison

Point `WT2DCS_REF` at the reference work directory containing `wt`, `wt_default_hq` and `dcs`. Set `WT2DCS_CONFIG` to a Python configuration for the same installations and a disposable work directory. Use the reference Python environment and disable bytecode writes when comparing read-only checkouts.

```text
python compare_readers.py target/release/wt2dcs.exe model
python compare_readers.py target/release/wt2dcs.exe texture
python compare_readers.py target/release/wt2dcs.exe detect
python compare_readers.py target/release/wt2dcs.exe aircraft
```

The WT NPZ filenames supply the test list. Expected arrays come from a fresh call to `models.mesh` because some archived exports predate the reader. The DCS check compares stored arrays, including triangle order and hidden and control flags, with a coordinate tolerance of 1e-5. A differing visibility result fails that case. Skin jobs use the local `src` folder beside the reference work directory. No reference data or game content is required by `cargo test`.
