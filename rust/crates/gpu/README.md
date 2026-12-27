# GPU ray queries

Build a `Bvh` from `&mesh.p`, optionally passing normals and group masks in original face order. The caller configures Rayon. Open a single `Card::best()` for the application, then construct one `Scene::new(&card, &bvh)` per mesh. The CPU tree can be dropped after upload, or retained for `cpu::cast`. No adapter is required for the CPU functions.

- `Scene::cast` and `Scene::camera` read back results. Their streaming forms `batches` and `camera_batches` yield a storage buffer to the caller for each chunk. `Card::dispatch` caches the compute pipeline by static WGSL source and entry point, with consecutive group-zero bindings. Queue order carries writes into the next pass. Call `Card::wait` to check asynchronous device errors.
- Each result is a 16-byte record `{ face: u32, u: f32, v: f32, t: f32 }`. The surface point is `u*A + v*B + (1-u-v)*C`. Face `0xffffffff` denotes a miss. K results are consecutive per ray. Visibility uses only `found()`. Rays use inclusive near and far parameters. Nearest uses the origin and radius (far) and consults the direction only when culling.
- A filter excludes overlapping group bits and discards front or back faces before selection. An omitted normal defaults to the winding normal. A missing group defaults to zero.
- Camera rays are orthographic. Pixel (0,0) is the supplied origin. Row-major pixel (x,y) adds `step * (x*right + y*up)`. Each dispatch adapts to elapsed submission and wait time and binding limits. No per-pixel input is uploaded.
- The triangle and node buffers each need to fit one storage binding. Geometry is f32. The default is watertight f32 projection for lists and cameras. Set `Filter::exact` to use double precision predicates when wgpu exposes shader f64. Other adapters use split products for projection. The CPU path uses f64 on the same f32 vertices.

## Verification

From the Rust workspace, set `WT2DCS_REF` to the parent of `dcs` and `pair`. The verifier reads the five pairs without writing game data. Use `cargo run --release -p gpu --example verify --` followed by one of the argument sets below.

| Arguments | Work |
| --- | --- |
| `0 build` | Build a 1.5M-face sample from the F-14B pair with four Rayon threads |
| `0 bench 0 f14b` | Load both scenes, measure camera and incoherent queries on the paired model, adapter 0 |
| `32 exact all` | Compare the flat f64 reference, CPU tree and every hardware adapter |
| `65536 tree 0` | Larger comparison with the accelerated f64 tree, adapter 0 |
| `2000000 exact all` | Full brute-force comparison, extremely slow |

Each count applies to both random and grazing rays per mesh. One quarter as many points are checked. The two error columns count first-hit rays and individual K slots (or nearest results). All runs request a 128 MiB storage binding cap. Benchmarks report both submission through completion and elapsed time including allocation and upload, excluding DXGI sampling. Windows process peak commit and sampled process-local graphics usage are in bytes. DXGI usage is sampled after each dispatch and can miss transient peaks.

Run `cargo test -p gpu --lib -- --include-ignored` on a machine with adapters to include the synthetic cross-adapter tests.