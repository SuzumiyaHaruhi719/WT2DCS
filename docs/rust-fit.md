# Making a new fit

Run from `rust`. Set `WT_GAME`, `DCS_GAME`, optionally `DCS_MODS`, and `RAYON_NUM_THREADS=4`.

```
wt2dcs fit f_14b__f14b OUT
```

This writes `OUT/align.json`. Pass its bytes to `shape::Fit::read`. The command uses the available model materials. A caller with a particular livery passes the materials it supplies to `fit::fit`, together with the DCS skin and part materials. Use the precise triangles from `dcs_read::aircraft_precise`. No stored fit is read during fitting.

The solver follows `align.py` in execution order. After global alignment it folds two stiff lattice corrections into the similarity, fits the flexible warp, then aligns moving parts on the warped aircraft. Each active node pair has a symmetric 3 by 3 block. The trace of each block divided by three gives a scalar system that can be factored once per ICP step and applied to all three axes in conjugate gradients. This keeps the bending term exact and avoids assembling a sparse matrix with one entry per sample and degree of freedom.

## Comparison

Use `WT2DCS_REF_MODELS=1` and set `WT2DCS_REF` to the directory with `wt` and `dcs` for the nine reference pairs. Unset `WT2DCS_REF_MODELS` for the Bf 109 K-4. In the following commands, `PAIR` is the full pair name and `KEY` the DCS suffix. Set `PYTHONPATH` to the project's `src` and `WT2DCS_CONFIG` to the reference configuration. Use a separate output directory for the results.

```
wt2dcs targets KEY OUT
wt2dcs fit PAIR OUT/fits/PAIR
python compare_fit.py OUT PAIR 1
python compare_fit.py OUT PAIR 2
python compare_fit.py OUT PAIR 3
python compare_fit.py OUT PAIR fits
```

For a pair absent from the reference directory, supply `OUT/wt/UNIT.npz` and `.mtl` from `wt2dcs model UNIT OUT/wt` and `OUT/dcs/KEY.npz` from Python's `edm_dump.dump`. The comparison uses SciPy's CPU neighbour search. The first six seed-1 runs used a separate harness with the same arguments and CPU search. Seed 2 saves the two 90,000-point visible skins before the first lattice step. All fits use those same points and the point-to-plane DCS-to-WT measure from `lattice.fit` after the serialized warp and before part transforms. The comparison prints stored, Rust, then Python results in seed order. The last field compares each pair of Python seeds. Run seed 3 for the pairs that miss a stored limit.

“Changed” counts part names present on one side only. “Max” is the largest Euclidean distance between corresponding vertices of any common fitted part, including similarity, warp and part transform. Times cover the fit call. Process peak commit includes model loading. GPU figures sample the Windows GPU Process Memory total committed counter across adapters about every 0.3 seconds and can miss short peaks. MB are decimal.


## Results

All ten pairs matched current Python seed 1 within the requested tolerances. Part names agreed exactly. The largest common-vertex difference was 0.813 mm or less, on the Mi-24P. The largest p50 and p90 differences on the common clouds were 0.001 and 0.044 mm or less, respectively. Two release runs produced byte-identical JSON on each pair.

Against the shipped fits, nine pairs passed the skin distance test, seven passed scale, and three passed every test (Mirage F1BE, F-15C and Viggen). Each distance entry gives p50 / p90 in millimetres. A zero rounded to three places means less than 0.0005 mm.

| Pair | Stored mm | Rust mm | Stored scale | Rust scale | Parts stored / Rust | Changed | Max mm | s | Commit MB | GPU MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f_86f2__f86f | 8.64 / 23.60 | 9.08 / 23.94 | 1.001095 | 1.000939 | 11 / 2 | 9 | 20.933 | 14.89 | 261.8 | 62.4 |
| f_14b__f14b | 13.26 / 37.56 | 13.26 / 37.56 | 0.996859 | 0.996859 | 39 / 44 | 1 | 60.187 | 23.21 | 679.1 | 141.9 |
| mig_15bis_ish__mig15bis | 7.27 / 30.31 | 7.30 / 30.20 | 1.000194 | 1.001659 | 7 / 6 | 3 | 72.211 | 16.25 | 317.1 | 62.4 |
| su_27__su27 | 5.03 / 35.73 | 4.93 / 35.23 | 0.997744 | 0.997168 | 90 / 6 | 8 | 33.321 | 22.42 | 350.7 | 62.4 |
| f_16c_block_50__f16c | 6.58 / 22.30 | 6.60 / 22.27 | 0.991924 | 0.991586 | 13 / 13 | 0 | 13.426 | 20.68 | 574.9 | 120.9 |
| mirage_f1c__f1be | 7.34 / 27.62 | 7.34 / 27.62 | 1.003021 | 1.003021 | 13 / 13 | 0 | 0.000 | 17.80 | 557.1 | 122.1 |
| f_15c_msip2__f15c | 12.57 / 158.09 | 12.57 / 158.09 | 1.005084 | 1.005084 | 7 / 7 | 0 | 0.000 | 20.21 | 442.7 | 121.1 |
| saab_aj37__ajs37 | 12.00 / 46.57 | 12.00 / 46.57 | 0.953529 | 0.953529 | 6 / 6 | 0 | 0.000 | 17.18 | 531.6 | 81.3 |
| mi_24p__mi24p | 19.58 / 2522.04 | 19.58 / 2522.00 | 0.978948 | 0.978952 | 8 / 8 | 0 | 34.601 | 17.98 | 608.1 | 114.8 |
| bf_109k_4__bf109k4 | 5.81 / 33.96 | 5.96 / 33.51 | 1.003159 | 1.001407 | 15 / 6 | 1 | 11.300 | 16.14 | 267.6 | 62.4 |

## Current Python across seeds

Ranges give the minimum and maximum across seeds. The last column compares corresponding part vertices at seed 1.

| Pair | Seeds | p50 mm | p90 mm | Scale | Parts | Changed vs stored | Max vs stored mm | Seed 1 vs Rust mm |
|---|---|---|---|---|---|---|---|---|
| f_86f2__f86f | 3 | 9.03–9.08 | 23.92–23.94 | 1.000578–1.000939 | 2–2 | 9–9 | 20.93–22.15 | 0.0000 |
| f_14b__f14b | 3 | 13.03–13.26 | 37.41–37.65 | 0.995823–0.997039 | 44–49 | 11–18 | 60.19–83.95 | 0.0000 |
| mig_15bis_ish__mig15bis | 3 | 7.27–7.30 | 30.20–30.31 | 1.000939–1.001659 | 6–6 | 3–3 | 71.94–72.56 | 0.0000 |
| su_27__su27 | 3 | 4.87–4.97 | 35.17–35.23 | 0.997168–0.999407 | 3–6 | 87–89 | 33.32–64.54 | 0.0000 |
| f_16c_block_50__f16c | 3 | 6.57–6.61 | 22.15–22.28 | 0.990866–0.991586 | 12–13 | 0–1 | 13.43–18.56 | 0.0000 |
| mirage_f1c__f1be | 2 | 7.18–7.34 | 27.62–27.72 | 1.003021–1.005136 | 11–13 | 0–2 | 0.00–56.63 | 0.0000 |
| f_15c_msip2__f15c | 2 | 12.57–12.57 | 158.09–160.59 | 1.002909–1.005084 | 4–7 | 0–3 | 0.00–112.54 | 0.0000 |
| saab_aj37__ajs37 | 2 | 11.97–12.00 | 46.52–46.57 | 0.953529–0.953730 | 6–7 | 0–1 | 0.00–54.83 | 0.0000 |
| mi_24p__mi24p | 3 | 19.58–19.64 | 2522.04–2524.17 | 0.978948–0.979504 | 8–9 | 0–1 | 34.55–50.98 | 0.8121 |
| bf_109k_4__bf109k4 | 3 | 5.96–5.98 | 33.51–33.66 | 1.001407–1.003081 | 6–7 | 11–12 | 10.91–11.68 | 0.0000 |

### Python against itself on the seven misses

For each of the three pairs of seeds, compare names and the full positions of vertices on common parts. The table gives the range of name counts and the worst scale and vertex changes.

| Pair | Largest scale change | Changed names | Largest vertex shift, mm |
|---|---:|---:|---:|
| bf_109k_4__bf109k4 | 0.001674 | 0–1 | 11.00 |
| f_14b__f14b | 0.001216 | 12–17 | 78.08 |
| f_16c_block_50__f16c | 0.000720 | 0–1 | 17.04 |
| f_86f2__f86f | 0.000361 | 0–0 | 8.64 |
| mi_24p__mi24p | 0.000556 | 0–1 | 22.95 |
| mig_15bis_ish__mig15bis | 0.000720 | 0–2 | 58.53 |
| su_27__su27 | 0.002239 | 2–3 | 47.92 |

- F-86F p50 rose 0.44 mm, beyond the 0.3 mm or 3% allowance and the 0.05 mm Python range. The stored fit includes gear groups that the current loose-part filter removes. All three fresh seeds selected only the two elevators.
- MiG-15bis and Su-27 also have stored groups excluded by the current rule. In particular, the Su-27 stored file contains moving nozzles. The change from 90 parts to six is much larger than the 2–3 name differences between fresh seeds.
- F-14B and F-16C maximum vertex differences from the stored fit are smaller than the corresponding maximum changes between Python seeds. For the Mi-24P the 34.60 mm stored difference exceeds the 22.95 mm seed spread. Its large p90 also occurs in Python.
- The installed Bf 109 K-4 has 16,910 WT triangles versus 19,216 in its stored fit, just over the 12% change threshold. No selection or numerical rules were adjusted to recreate earlier fits.

## Checks and timing boundaries

Release binaries were built on the home PC with `cargo build --locked --release -j 4 -p wt2dcs` and `cargo test --no-run --locked --release -p fit -j 4`. All four pulled unit tests passed here. `cargo clippy --locked --release -j 4 -p fit -p wt2dcs --all-targets -- -D warnings` and `cargo fmt --check` passed.

The four-thread F-14B fit took 23.21 s on the reference inputs. The entire CLI including readers, reference loading and target discovery took 43.34 s. With the installed models the final run took 27.61 s for fitting, 45.31 s end to end, 831.9 MB peak commit and 132.5 MB sampled GPU commit. Both fitting runs met the 40 s and 1 GB targets. The complete CLI exceeded 40 s. The live DCS reader returned 810,249 triangles versus 810,253 in the reference, with 42 versus 44 independently fitted parts. That reader difference remains open.

`wt2dcs fit f_86f2__mi24p OUT` failed at a median of 317 mm and wrote no fit. Two additional F-86F reference variants ran through the same command with a modified WT archive. Removing faces of group `elevator0` left 24,829 triangles and gave 9.33 / 28.13 mm. Keeping the 200 largest faces by area gave 14.91 / 316.58 mm. These are crash checks using the fitter's own reported distances. The 200-triangle result has large gaps.
