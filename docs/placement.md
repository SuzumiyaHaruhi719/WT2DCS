# Shape and projection

From the Rust workspace set `WT_GAME`, `DCS_GAME` and `RAYON_NUM_THREADS` as for the [readers](readers.md). Use an empty output directory per pair. The CLI writes diagnostic files there. The library builds the fields in memory.

```text
cargo run --release -p wt2dcs -- shape f_86f2__f86f out
cargo run --release -p wt2dcs -- project f_86f2__f86f out
python compare_place.py f_86f2__f86f out
```

* `shape` reads the stored gzip fit, writes `geo.npz` and `<key>.surf.npz`. The first two columns of `range` are the maximum openness per side, the last two are the minima. The Rust object retains the two earlier poses, the skin index and the sheet fields.
* `project` runs shape, emits a map for every nonempty texture and group in `maps` and exercises expansion when a card is present. `rim` is a two-row array of texel and source row. Row indices such as `sure` and `oi` address the compact list. The two 16-bit weights are A,B for DCS and B,C for WT. The unused WT weights on a miss have no meaning.
* `WT2DCS_CARD` takes an adapter index in the GPU verifier's order, or `cpu`. Without this setting the best available adapter is used, falling back to CPU when none opens. `WT2DCS_MAP` restricts diagnostic export to names containing that text.
* `WT2DCS_REF` names the parent of `dcs`, `wt` and `pair`. For independent comparisons, set `WT2DCS_REF_MODELS=1` to substitute the Python model exports (the DCS installation still supplies material inventory and texture plan). `WT2DCS_SAVED_GRIDS=1` additionally substitutes the saved outline and relief grids. Leave both unset to exercise the complete implementation. `WT2DCS_GAPS=1` compares 50,000 area-weighted painted DCS samples against both WT soups with nearest queries.
* The comparison reports fractions and saves three indexed PNGs. Yellow marks coverage, red marks a hit versus miss, cyan marks two hits on different faces over 0.2 mm apart. Empty background and matching texels use dark blue and gray. If topology differs, the check compares physical positions even where numeric face IDs match.

## Painter interface

Pass a shared `gpu::Card` or `None` to `shape::Cast::new` with DCS positions and hidden flags. Use `dcs_read::aircraft_precise` for the f64 positions needed by `shape::surfaces`. `shape::place` consumes the fit and grid selection by reference or value as indicated in its signature. Use `Grids::Build` in the converter. Construct a `project::Projector` once and reuse one `Texture` per target across its groups. Drop each `Map`, `Atlas` and `Buffers` after painting.

`Map::rim` builds the row lookup. The high bit indicates cover. Mask it off to get the source row. A row index below the number of covered texels indicates fill including the margin. `Projector::expand_row` is the CPU lookup. `Projector::expand` provides the same table on the card. Use `Projector::expand_batches` to consume successive buffers without retaining the entire table. The callback receives the first row index in each batch and the corresponding buffer. Each table record is five 16-byte words matching `Expanded`. The flags encode hit, sure and inside from least to most significant bit. The last record is empty. The image and table each split independently at a whole number of records within the smaller of 32 MiB and the binding limit. The first buffer's size gives the stride between chunks. Set the hits argument of `rim` to false to omit multiplicity counting and WT position values.

