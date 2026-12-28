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

## Skin projection and stock textures

These changes deliberately depart from the Python reference. The plain comparison uses the chosen paint and a five-pixel border over the original DCS picture. The edge uses the nearest painted colour with weight `1 - distance / 6` out to five pixels. It applies to diffuse RGB and the green and blue RoughMet channels. DCS supplies the red shading channel.

- `project/src/raster.rs` groups faces sharing corners in both model space and UV space. For overlaps separated by more than 20 cm it uses exposed area and the exposed-area centroid of each chart. An offset pair can share only part of its UV coverage. Keep the complete upper chart at a cut-out. Allow the denser partial copy only where both projections belong to the lower group. Comparable copies can defer to the existing group vote. A second triangle on the same undecided chart cannot cast a third vote on a shared edge. Small repeated fittings and displaced panels with unequal coverage have separate density checks. These are heuristics. A larger chart can still own a texel that is closer to another part.
- `project/src/refine.rs` eases a normal projection toward a vertical sample on matching dorsal slopes. This protects plan-view markings and can increase three-dimensional distance. Before filling a gap, bound all faces in its UV neighbourhood using a grid of at most 256 by 256 cells. Intersect each face's bounds with the affine image of the cell. Wrapped repeats also contribute. A cell spanning at most 16 cm leaves room for a 35 mm nearest-point search. An empty ray there requires an aligned donor within 12 mm or agreeing donors straddling the gap. A suspect hit there can use one aligned neighbour. Elsewhere only an offset front hit with four agreeing neighbours qualifies. The WT replacement must continue on the same smooth part and material. Its exposure is measured at the point itself, since a face can run on beneath a neighbouring panel, and a covered point is refused. The donor must be exposed too. Otherwise one recovered point could count as paint on a blank part and have all of it filled. A gap has to close for nine tenths of its texels. Only the rim of a wide gap has neighbours, and paint there would steer the fill of everything behind it. Recovered points cannot seed searches. Explicit redirects are protected.
- `paint/src/atlas.rs` compares each missing region's edge against painted neighbours and empty space. It also counts nearby WT triangles facing the panel. At least half the region needs that contact, or the painted boundary must be at least as long as the exposed boundary and the island must have at least as much paint as the gap. Fill only uses the island's own donors. A fully occluded face behind a closed lid keeps stock even when a ray hits the WT lid.
- `wt2dcs/src/finish.rs` carries the diffuse decision to RoughMet at its output resolution. The edge remains five pixels wide. A material with no paint keeps its DCS binding. With no readable stock picture the corresponding channel retains the previous fill. The converter logs missing diffuse textures and records that fallback in the generated Lua.

A small cache reuses exact corner matches before quantisation. CPU projection stores two-sided triangles in 48 bytes and tests four child boxes together. The flat reference and accelerated walk use the same double-precision face predicates. The CPU computes the dominant axis and shear once per ray. It rejects outside triangles before dividing for depth and chooses the ray or nearest-point traversal before entering the tree. The GPU still gets full triangles. The painter reuses the missing-region mask, skips fully painted islands and empty edge tiles, and excludes uncontested votes from ranking while counting their targets.

During composition, release the expanded group rows before allocating masks. Pack the gap size and rim decisions into the missing mask so that connected-component labels can be released before inpainting. Trim the compressed RoughMet and support buffers to the encoded length after each sheet.

For regression tests compare the open and closed air brake, since a closed view hides most of the well. Measure source positions separately from RGB. A repeated colour can hide a distant hit. Compare encoded bytes by BC7 block, allowing for the Lanczos filter footprint at every mip level.

When scoring shared texels, keep the material grouping fixed across builds. Also measure the production material split separately. For example, the two P-51D wing materials can receive separate DDS files. Two exposed points on one material at the same UV and more than 40 cm apart cannot both lie within 20 cm of a single source. This proves a conflict. It leaves the choice of the best owner open.

### Replay with production material splits

Run the material split before rasterisation and apply the same resulting sheets to all builds. The replay uses normal rays, stripes, stock images and the fill decisions. It samples six exterior views at 44 samples per metre and assigns each surface sample to the dominant normal axis. The test covers 67 aircraft and 629 sampled sheets at up to 512 pixels, totalling 8,811.70 m². A real conversion also runs placement, the full painter, inference, repair and encoding.

| Measure | Speed baseline | 0.4.0 | First revision | Current, without gap recovery |
| --- | ---: | ---: | ---: | ---: |
| Direct source over 20 cm away, m² | 129.63 | 112.43 | 111.02 | 110.19 |
| Invented exterior, m² | 261.82 | 146.17 | 137.64 | 146.04 |

The replay has no exposure values, so the gap recovery is left out of the last column. It can only turn invented paint into direct paint. The distant area is at or below both older baselines for every aircraft. The invented area exceeds 0.4.0 on eight aircraft by at most 0.006 m². Wide gaps used to be recovered as well, which gave 132.29 m², but the painted rims changed how the rest was filled, for better on an F-16C canopy frame and for worse beside an F-14A vent. A stricter local test fails. Flag a direct sample when it becomes invented or its direct source moves any distance farther in 3D. Within a view and sheet, connect eight-neighbour pixels separated by less than 8 cm in model space. Count each region of at least 5 cm². The first revision had 1,862 regions against 0.4.0 and 16,410 against the speed baseline. With wide gaps recovered the counts were 134 and 17,022. No shared-texel exceptions were subtracted. Each axial pixel already represents at least 5.16 cm² at this resolution. Check the images separately for changes in stock paint, colour boundaries and the final repair pass.

### Earlier unsplit replay

The following figures describe the first revision, before counting the material splits in the replay.

The fixed comparison used 67 aircraft, 583 sheets capped at 512 pixels, synthetic stripes and six exterior views at 44 samples per metre. It used the CPU normal-ray replay with repair disabled. The following figures cover this workload only.

| Measure | Speed baseline | Regional fill | Revised |
| --- | ---: | ---: | ---: |
| Direct paint over 20 cm away, m² | 170.45 | 153.09 | 151.45 |
| Invented exterior, m² | 261.19 | 146.24 | 137.53 |
| Largest process commit, MiB | 289.83 | 289.91 | 273.27 |

No aircraft exceeded the speed baseline on either area. Against regional fill alone, 39 aircraft gained some distant paint and four gained invented paint. The totals do not imply every shared marking improved.

For each aircraft, alternate baseline and revised builds in both orders. Sum times across its main and additional sheets before comparing a pair. Across 810 pairs (6 to 256 per aircraft) the smallest estimated decreases were 0.96% elapsed and 7.93% CPU. Individual 95% paired log-ratio intervals excluded zero. Repeats were adaptive, with no adjustment for multiple comparisons. Peak commit was lower on all 67 replay medians. Single initial runs exceeded the archived regional peaks by 0.12 MiB on P-47D and 0.06 MiB on TF-51D. For 16 fresh alternating pairs on each aircraft the respective medians fell from 49.96 to 48.19 MiB and 35.99 to 34.78 MiB. Use separate native conversions to check the brake well and fine markings.

A lower bound applies only at this resolution and grouping, with the existing direct texels kept direct. Exclude samples more than 20 cm from every placed WT triangle. At each texel any set of correctly painted samples must fit inside a 40 cm neighbourhood of each of its members. Subtract the heaviest such neighbourhood from the total sampled weight at that texel. Summing these deficits gives at least 102.82 m² of distant paint. Allowing a separate source per material reduces the bound to 63.91 m². These two bounds alone cannot predict how much a material split would save. Of the invented area, 33.66 m² has a nearby aligned WT surface at the raster owner. The tests leave open whether those sources can be used safely.

On three separate full CPU conversions the revised peaks were 1,499.38 MiB on F4U-1D, 1,064.17 MiB on Bf 109 K-4 and 1,407.27 MiB on F-15C. The open F-15C brake well kept 0.75146 of 0.77223 m² within eight RGB levels of stock. Native MiG-29A nose and spine projections kept 0 and 0.332 cm² of orange. The FF test kept 0.459 cm p95 lateral error and 120.731 cm² of ring mismatch. Full conversions were unpaired. No GPU or in-game validation was performed for this revision.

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
