# Sources and licenses

The release archive carries the full license texts of all Rust crates in `licenses/crates.txt`, written by [packaging/licenses.mjs](packaging/licenses.mjs).

The conversion code is distributed under GPL-3.0-only. The following components retain their own licenses.

## Files and reference material

- `src/wt2dcs/edmlib/{__init__,parser,reader,types}.py` are the MIT-licensed parser from [DCS-EDM-Blender-Importer, 13cc40b](https://github.com/devozdemirhasancan/DCS-EDM-Blender-Importer/tree/13cc40b). Its copyright and terms are in [edmlib/LICENSE](src/wt2dcs/edmlib/LICENSE).
- The original readers `wtpack.py` and `wttex.py` follow published file layouts from [Gaijin DagorEngine](https://github.com/GaijinEntertainment/DagorEngine), BSD-3-Clause. The module headers identify the reference files. Skinned geometry also follows [dynamic scenes](https://github.com/GaijinEntertainment/DagorEngine/blob/main/prog/engine/shaders/dynSceneRes.cpp) and [skinned mesh layout](https://github.com/GaijinEntertainment/DagorEngine/blob/main/prog/dagorInclude/shaders/dag_shSkinMesh.h).
- [LaMa](https://github.com/advimman/lama) and the [TorchScript model](https://huggingface.co/okaris/simple-lama/blob/main/big-lama.pt) use Apache-2.0. The release archive contains the unmodified weights in `models/big-lama.pt` with [their license](packaging/LaMa-LICENSE.txt). A build from source downloads them. The converter verifies SHA-256 `7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c` before use.

## Direct dependencies

| Distribution | License and source |
| --- | --- |
| Python | [PSF-2.0](https://github.com/python/cpython) |
| setuptools (build) | [MIT](https://github.com/pypa/setuptools) |
| numpy | [BSD-3-Clause](https://github.com/numpy/numpy) |
| scipy | [BSD-3-Clause](https://github.com/scipy/scipy) |
| pillow | [MIT-CMU](https://github.com/python-pillow/Pillow) |
| opencv-python-headless | [MIT packaging](https://github.com/opencv/opencv-python), [Apache-2.0 OpenCV](https://github.com/opencv/opencv) |
| numba | [BSD-2-Clause](https://github.com/numba/numba) |
| embreex | [BSD-2-Clause wrapper](https://github.com/trimesh/embreex), [Apache-2.0 Embree](https://github.com/RenderKit/embree) |
| meshoptimizer | [MIT](https://github.com/zeux/meshoptimizer) |
| zstandard | [BSD-3-Clause](https://github.com/indygreg/python-zstandard) |
| pyooz | [GPL-3.0-or-later, source distribution](https://pypi.org/project/pyooz/0.0.8/#files) |
| etcpak | [MIT bindings](https://github.com/K0lb3/etcpak), [BSD-3-Clause codec](https://github.com/wolfpld/etcpak) |
| warp-lang | [Apache-2.0](https://github.com/NVIDIA/warp) |
| torch | [BSD-3-Clause](https://github.com/pytorch/pytorch) |

Binary wheels carry additional component notices, including NVIDIA runtime terms. Game content and skins are excluded from the package.

## Windows application

The native window in [app](app/) uses Tauri 2 and the installed Microsoft Edge WebView2 runtime. The direct crates below are distributed under their respective licenses. [Cargo.lock](Cargo.lock) lists the resolved versions.

| Crate | License and source |
| --- | --- |
| tauri 2.13.1 | [MIT or Apache-2.0](https://crates.io/crates/tauri/2.13.1) |
| tauri-build 2.8.1 | [MIT or Apache-2.0](https://crates.io/crates/tauri-build/2.8.1) |
| serde 1.0.230 | [MIT or Apache-2.0](https://crates.io/crates/serde/1.0.230) |
| serde_json 1.0.157 | [MIT or Apache-2.0](https://crates.io/crates/serde_json/1.0.157) |
| rfd 0.15.4 | [MIT](https://crates.io/crates/rfd/0.15.4) |
| tempfile 3.27.0 | [MIT or Apache-2.0](https://crates.io/crates/tempfile/3.27.0) |
| winreg 0.55.0 | [MIT](https://crates.io/crates/winreg/0.55.0) |
| windows-sys 0.61.2 | [MIT or Apache-2.0](https://crates.io/crates/windows-sys/0.61.2) |

## Rust game readers and comparison CLI

The Rust EDM implementation follows the MIT-licensed edmlib files listed above. The index sequence decoder implements the [meshoptimizer index sequence format](https://github.com/zeux/meshoptimizer/blob/master/src/indexcodec.cpp) (MIT, copyright Arseny Kapoulkine). The CPU caster uses the robust edge test described in [Embree's Plücker intersector](https://github.com/RenderKit/embree/blob/v4.4.0/kernels/geometry/triangle_intersector_pluecker.h) (Apache-2.0). Oodle support uses the Rust port [oozextract](https://github.com/lvlvllvlvllvlvl/oozextract), derived from [ooz](https://github.com/powzix/ooz) via zao's fork. The port declares MIT. This distribution retains GPL-3.0-only for the combined work.

Direct crates are pinned in [Cargo.lock](Cargo.lock). Sources are available on crates.io.

| Crates | Licenses |
| --- | --- |
| bcdec_rs, lzma-rs, oozextract, zip, zstd | MIT |
| base64, clap, flate2, glam, half, image, indexmap, memmap2, png, rayon, regex, serde, serde_json, tempfile, thiserror | MIT or Apache-2.0 |
| encoding_rs | (MIT or Apache-2.0) and BSD-3-Clause |
| bytemuck | Zlib, MIT or Apache-2.0 |
| walkdir | Unlicense or MIT |

## Rust GPU caster

| Crate | License used |
| --- | --- |
| glam, rayon, thiserror, wgpu, pollster, windows | MIT |
| bytemuck | MIT |
| npyz | MIT |

## Rust texture output and repair

| Component | Licence |
| --- | --- |
| [ctt-bc7enc-rdo and prebuilt BC7e kernels](https://github.com/cwfitzgerald/ctt) | MIT or Apache-2.0 or Zlib bindings, Apache-2.0 BC7e |
| [tempfile](https://crates.io/crates/tempfile) | MIT or Apache-2.0 |
| [rayon](https://crates.io/crates/rayon), [thiserror](https://crates.io/crates/thiserror), [memmap2](https://crates.io/crates/memmap2), [sha2](https://crates.io/crates/sha2), [rustfft](https://crates.io/crates/rustfft), [wgpu](https://crates.io/crates/wgpu), [pollster](https://crates.io/crates/pollster) | MIT or Apache-2.0 |
| [matrixmultiply](https://crates.io/crates/matrixmultiply) | MIT or Apache-2.0 |
| [bytemuck](https://crates.io/crates/bytemuck) | Zlib or MIT or Apache-2.0 |
| [zip](https://crates.io/crates/zip) | MIT |
| [LaMa](https://github.com/advimman/lama) | Apache-2.0, weights included in the release archive |

## Rust painter

The painter uses the workspace crates soup, gpu and fill. Direct external
dependencies are bytemuck (Zlib, MIT or Apache-2.0), glam, rayon, regex,
serde, serde_json, tempfile and thiserror (MIT or Apache-2.0).
