# The converter in Rust

Why: the Python version downloads 3 GB, needs an NVIDIA card, takes 4-9 minutes and up to 7.5 GB of memory. It stays in the repository as the reference until every step here gives the same
result; then it goes.

## Goals, measured

| | Python today | Rust, limit |
|---|---|---|
| Memory (peak commit), 4096 textures, F-14B | 7.5 GB | 2.5 GB |
| Graphics memory | 2-4 GB | 2 GB |
| F-86F / F-14B, whole conversion | 225 s / 530 s | 60 s / 120 s |
| Graphics cards | NVIDIA | anything with DirectX 12 or Vulkan |
| Download | 3 GB | 0.3 GB with the repair model |

These are limits to work towards, not facts. Every step reports its time, peak commit and peak graphics memory; a step over its share is not done.

## Steps

Each step reads what the step before wrote, so each can be built and compared alone: the test takes the Python version's data as input and compares the output with the Python version's.

| Crate | From the Python files | In -> out | Same means |
|---|---|---|---|
| `soup` | - | common types, npz/json in and out for tests | - |
| `wt-read` | wtpack, wttex, models | game folder -> model, materials, textures | equal arrays; equal pixels |
| `dcs-read` | edm_dump, edmlib, run.targets | DCS folder -> model, materials, stock textures | equal triangles, flags, names |
| `shape` | lattice.place, bake.WT, outline, relief, bake.surfaces | both models + stored fit -> War Thunder model laid onto DCS's | places within 0.1 mm for 99.9 % |
| `gpu` | (new) | rays against a model, texel passes, wgpu compute | against a slow exact CPU caster |
| `project` | bake | texel -> place on War Thunder's model, per texture and group | same face or same place (0.2 mm) for 99.8 % of texels |
| `paint` | compose, paint, patches | maps + skin -> finished textures | off by more than 8/255 on under 0.2 % of pixels |
| `fill` | paint.lama, clean_wt_textures | the repair model without PyTorch | mean difference under 2/255 inside the holes |
| `repair` | lookfix, judge | finished textures -> repaired | same repairs taken on 20 liveries, at most 1 in 50 different |
| `dds` | dds, bc7 | picture -> BC7 with mip levels | PSNR not lower than etcpak's by 0.2 dB |
| `fit` | align | both models -> a new fit | median distance not worse |
| `wt2dcs` | run, __init__, serve | command line, one JSON object per line for the window | - |

## Rules for all crates

- **Memory.** One texture at a time. Pictures are bytes (`u8`), never floats kept for later; floats only for the texels a pass is working on. Game packs and model files are memory-mapped. No
  clones of whole models or pictures: borrow or move. What a step does not hand on is dropped at its end. Lists per texel hold covered texels only.
- **Graphics card.** `wgpu`, compute shaders in WGSL. One device for the program, made in `gpu`. Ask the adapter for its limits and split work to fit (`max_storage_buffer_binding_size`); never
  hold a frame longer than 0.5 s (Windows resets the driver at 2 s): cut dispatches. No CUDA, no vendor extensions.
- **Rays.** One ray caster for all steps: a wide BVH built on the CPU with `rayon`, traversed on the card. Rays answer face, two weights and distance; faces can be left out by direction (one-sided
  sheets lie in the very same place on wings: filter per ray by the normal, do not step past a hit), by a bit mask, and a ray can ask for the next hits behind the first.
- **Processor.** `rayon` with the number of threads from the settings.
- **Same rules, not same code.** The comments in the Python files say which fault a line cured; carry the rule and its number over, and a test for it where that is cheap. Do not re-tune. Where the
  Python code works around slow Python (caches, helper processes, files as memory), write what is natural in Rust.
- Errors: `thiserror` in the crates; the text says what the user can do. No `unwrap` on anything from a file.
- Licences: only crates that fit GPL-3.0; `THIRD_PARTY.md` lists them. Oodle: the GPL decompressor `ooz`, built in or rewritten.
- No absolute paths, no personal strings, no game files in the repository. Test data is given by the environment variable `WT2DCS_REF`; tests that need it are `#[ignore]`d and say so.

## Test set

F-86F (one texture), MiG-15bis (decal sheet), Mirage F1BE (three textures), F-16C, Su-27 (art on the second sheet, wings as double sheets), F-14B (large, moving wings), Mi-24P (rotor), F-15C.
