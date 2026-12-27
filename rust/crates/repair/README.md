# Self-repair

Call `repair::improve` after painting, before DDS encoding. Supply the moved WT mesh and its cleaned images, and the DCS mesh with mutable RGB textures and optional stock RGB images. Rows start at the top. A `Material` maps one index of `Mesh::mats` to a texture index in that model, or `None` for an occluder. Set `blank` for materials removed by the livery and `decal` for materials using the second UV set. Give just the decal texture a separate alpha slice. The mesh must retain part names for store and gear exclusion.

Pass the shared `gpu::Card` or `None` for CPU casting, and `|_| {}` if previews are not needed. The observer receives each candidate before applying the round. Its three RGB panels are WT, current DCS and proposed DCS. Changes use indices local to the indicated texture. Only accepted patches are in the return value. A later device error may leave an earlier round applied in memory. Discard the working buffers on error.

The 5 mm cameras use overlapping row tiles. A 22-row margin covers the gap filter (1 + 6 + 8), erosion (2), opening (2 + 2) and the neighbour for the rim score (1). The optional card cache keeps covered runs only. Cached geometry is independent of colour and opacity stays fixed. When a patch or its stock guard changes, mark the affected views and recount the corresponding cells across all views. On smaller adapters the same tile operations can run on the processor.

## Verification

Run `cargo test -p repair --lib --release` in the Rust workspace for the synthetic panel and morphology tests. Build the two examples with `cargo build --release -p repair --examples`. Run python examples/decal.py verify 0 to check offset decal opacity against the CPU without game files. The examples take no part in conversion.

Set `WT2DCS_REF` to the folder containing `skin`, `pair`, `look`, `look3` and `look4`. Run these commands in an empty writable scratch folder, with `examples` pointing at this crate's examples directory and the compiled binaries on PATH.

```
python examples/fixtures.py labels TAG ...
labels
verify TAG 0
python examples/compare.py TAG ...
```

Repeat `verify` once per tag before comparison. The last argument is the adapter index printed by the example, or `cpu`. Timing includes BVH construction, stock guards, every repair round and the observer, excluding fixture loading and disk export. Windows reports peak process commit and samples the adapter's local usage every 25 ms. The RGB scratch files are mapped writable and restored at completion. Re-export a tag after an interrupted verification.

The comparison prints the reference and actual counts, changed pixels on each side, their union, pixels over 8/255, changes outside the reference difference mask, total proposed writes in accepted patches and the over-tolerance percentage. The review sheets put the reference on the left and Rust on the right.
