# WT2DCS

[中文说明](README.zh-CN.md)

Converts War Thunder aircraft skins to DCS World liveries. Drop a skin folder or ZIP on the window. The program finds the matching aircraft, lays both 3D models over each other, carries the paint, gloss and metal across, checks the result, fixes what it can and installs the livery.

> **I only provide this tool.** It comes with no skins. If you want to convert a skin, ask its author for permission first. The same goes for sharing the result.

![The WT2DCS window](docs/window.png)

## Download

Get `WT2DCS-…-windows-x64.zip` from [Releases](../../releases/latest), unpack it on any drive, outside the game folders, and start `wt2dcs.exe`. Everything it needs is in the archive, including the 206 MB model that fills in missing paint.

You need:

- Windows 10 or 11, 64 bit, with the [WebView2 runtime](https://developer.microsoft.com/microsoft-edge/webview2/) (already part of Windows 11)
- War Thunder and DCS World installed on the same PC. The program reads both games and changes neither installation.
- 5 GB of free disk space at the save location, and on the drive with `Saved Games` if liveries are installed
- a DirectX 12 or Vulkan graphics card for normal speed. Without one it runs on the processor and is slower.

The program is not signed, so Windows may warn you on the first start.

## Use

1. On the first start, confirm the two game folders and choose where converted files are saved. The default is the `data` folder beside the program. You can change it later in the settings.
2. Drop one or more skins on the window. You can also convert War Thunder's own paint schemes.
3. Finished liveries are also copied to `Saved Games\DCS\Liveries`, because DCS only looks there. Turn this off in the settings if you want to look at the files first.

A small aircraft such as the F-86F takes about a minute, a large one such as the F-14B about 6 to 8 minutes. Memory use peaks at about 2.6 GB.

## Aircraft and known flaws

The DCS aircraft must be installed. `wt2dcs list` shows what the program finds on your PC. The F-15EX and Su-35S need their DCS mods (F-15EX V3, Su-35 EFM).

The flaws come from comparing 111 finished liveries with War Thunder in rendered pictures. Most aircraft were checked with one livery. More were checked for the F-15C and F-15EX (11 each), Su-27 (10), J-11A (9), F-16C and Su-33 (4 each) and F/A-18C (2). "–" means no wrong spot of 20 cm² or more was found. Smaller ones are possible, and another skin can show flaws that these did not.

### Jets

| DCS aircraft | War Thunder skins of | Known flaws |
| --- | --- | --- |
| A-10A | A-10A Late, Early | A step in the artwork at one aileron. A small coloured patch low on the right front fuselage. |
| A-10C | A-10C, A-10A Late | – |
| A-10C II | A-10C | The underside of the two inner wing pylons keeps DCS's own metal. |
| AJS 37 | AJS37, AJ37 | The mounting strips of the wing pylons stay white. |
| AV-8B N/A | AV-8B (NA), AV-8B Plus | – |
| F-4E | F-4E | Small openings at the right air intake and the nose are filled differently. A strip under the tail is darker. |
| F-5E FC | F-5E, F-5E (AIDC) | – |
| F-14A-135-GR, Early, F-14A-95-GR | F-14A Early, F-14A IRIAF | The coloured strip in the slat gap under the wings is missing. On the 135-GR the border between body and nozzles differs. |
| F-14B, F-14B(U) | F-14B | The fairings on top of the fins are blotchy. Colours are off by a few centimetres at the wing roots. Dark grooves beside the spine. |
| F-15C | F-15C MSIP II, F-15J, F-15C GE | Flare covers under the fuselage get one colour or a grid. The light strips on nose and tail booms and the wing tip edges share texture between left and right, so one side can have the wrong colour. Reported and being looked into: with the air brake open, its bay shows one plain colour. |
| F-15E | F-15E | – |
| F-15EX (mod) | F-15EX, F-15I, F-15E | Flare covers as on the F-15C. Colour differs at the ends of the tail booms and beside the grilles behind the cockpit. |
| F-16C bl.50 | F-16C Block 50 | The colour border above the air intake is a few centimetres off. The flare dispenser grid and a narrow edge at the tail differ. |
| F/A-18C | F/A-18C Late, Early | The wing tip rails take the main colour of the airframe instead of their own. Thin lines at the flaps and the airbrake. |
| F-86F, F-86F FC | F-86F-35, F-86F-40, F-86F-2 | – |
| F-100D | F-100D | The edges of two bays under the wing roots are light instead of dark. |
| F-104G | F-104G, F-104S, F-104J | – |
| J-11A | J-11A, Su-27, J-11, Su-33 | The fairings beside the two air intakes share texture and get the same colour. A round cover under the left wing root can be coloured wrongly. The flare dispensers on the back differ. |
| JF-17 | JF-17 | – |
| L-39C, L-39ZA | L-39ZA | – |
| M-2000C | Mirage 2000C-S5, C-S4 | The colour border at the fairing on top of the fin is a few centimetres off. |
| MiG-15bis, MiG-15bis FC | MiG-15bis, MiG-15bis ISh | – |
| MiG-19P | MiG-19PT, MiG-19S | – |
| MiG-21bis | MiG-21bis, MiG-21bis-SAU | The ring inside the nose intake has the airframe colour instead of dark grey. A light patch at the nozzle. |
| MiG-29A, MiG-29G, MiG-29 Fulcrum | MiG-29 (9-12), MiG-29G | Reported and being looked into: pieces of the pattern can break up behind the canopy and next to the round opening on the spine. |
| MiG-29S | MiG-29 (9-13) | A bare metal ring and a dark edge at the engine nozzles. |
| Mirage F1BE, CE, EE, C, C-200 | Mirage F1C, F1C-200, F1CT | – |
| Su-25 | Su-25 | – |
| Su-25T | Su-25T | The row of flare tubes at the base of the fin is shifted. |
| Su-27 | Su-27, J-11, J-11A, Su-27SM, Su-33 | Fairings beside the air intakes and the round cover as on the J-11A. A round cover on the back can be coloured wrongly. |
| Su-33 | Su-33, J-15T | The flare dispensers on the back cut into artwork. Small marks at the wing fold and in front of the nozzles. |
| Su-35S (mod) | Su-35S | A dark triangle at the side near the tail. A red marking at the nose is damaged. |

### Helicopters

| DCS aircraft | War Thunder skins of | Known flaws |
| --- | --- | --- |
| AH-64D | AH-64E, AH-64D | – |
| Ka-50 | Ka-50 | The stub wings are lighter. The tail fairing has dark instead of red paint. |
| Ka-50 III | Ka-50 | Vents behind the rotor and the underside of the stub wings differ. |
| Mi-8MTV2 | Mi-8TV, Mi-8AMTSh | – |
| Mi-24P | Mi-24P, Mi-24V | The rotor blades keep DCS's own paint. |
| OH-58D | OH-58D | – |
| SA342M, L, Minigun, Mistral | SA 342M | The warning labels beside the engine are cut off (M, L, Minigun). The skids keep DCS's brown (Minigun, Mistral). |
| UH-1H | UH-1D | – |

### Propeller aircraft

| DCS aircraft | War Thunder skins of | Known flaws |
| --- | --- | --- |
| Bf 109 K-4 | Bf 109 K-4 | A grille under the nose is painted over. The propeller keeps DCS's dark green. |
| F4U-1D, F4U-1D CW | F4U-1D, F4U-1A, Corsair F Mk II | A dark opening under each wing is painted over. |
| Fw 190 A-8 | Fw 190 A-8 | – |
| Fw 190 D-9 | Fw 190 D-9 | The dark gaps along the flaps are missing. |
| I-16 | I-16 Type 28, Type 24 | The propeller keeps DCS's own paint. |
| La-7 | La-7, La-7B-20 | – |
| Mosquito FB Mk VI | Mosquito FB Mk VI | – |
| P-47D-30 | P-47D-28, P-47D | – |
| P-51D-25, P-51D-30, TF-51D | P-51D-20, P-51D-5 | – |
| Spitfire LF Mk IX, CW | Spitfire Mk IXc, LF Mk IXc CW | – |

Some variants share one livery folder in DCS, so one conversion serves both: P-51D-25 and P-51D-30, and the F-86F and MiG-15bis with their FC versions. For the F-5E, only the FC model works; the model of the 2024 F-5E remaster is encrypted and cannot be read.

Not possible, because War Thunder has no such aircraft: MB-339, C-101, Yak-52, CH-47F, C-130J and Christen Eagle II.

## General limits

- Gloss and metal come from War Thunder (RoughMet textures). Rivets and panel lines stay those of the DCS model, because they belong to its shape.
- The two games use different 3D models. Where the shapes differ, paint can be slightly off.
- DCS sometimes uses the same piece of texture in several places, for example on both wing tips. If the War Thunder skin has different colours there, only one side can be right.
- Only the Su-27, F/A-18C and P-51D were looked at in the game. All others were checked in rendered pictures. Please look at yours in DCS and [report](../../issues) what is wrong.

## Command line

```powershell
wt2dcs setup --game "D:\War Thunder" --dcs "D:\DCS World" --work "D:\wt2dcs-work"
wt2dcs list
wt2dcs detect .\skin.zip
wt2dcs convert .\skin.zip --aircraft f86f --name "Display team"
wt2dcs convert --default --aircraft f1be
```

Results go to `liveries\<DCS unit>\<name>\` in the work folder. The command line never installs anything. More options are in [docs/command-line.md](docs/command-line.md).

## Build

Windows x64 with MSVC. The Rust version is pinned in `rust-toolchain.toml`.

```powershell
cargo build --release --locked -p wt2dcs-app
```

A build from source downloads the [repair model](https://huggingface.co/okaris/simple-lama/blob/main/big-lama.pt) on the first conversion. To avoid that, put the file next to the program as `models\big-lama.pt`. The program checks its SHA-256.

`src/wt2dcs` is the older Python version, kept as the reference for the Rust code.

## License

[GPL-3.0-only](LICENSE). Other components are listed in [THIRD_PARTY.md](THIRD_PARTY.md). This is a fan project with no connection to Gaijin Entertainment or Eagle Dynamics. War Thunder and DCS World are trademarks of their owners.
