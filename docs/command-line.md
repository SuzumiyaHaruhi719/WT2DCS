# Command line

The same program opens the window without arguments and handles these commands.

For command line use, set `$game`, `$dcs` and `$work` to the two game roots and a writable staging directory outside the games and Saved Games.

```powershell
wt2dcs setup --game "$game" --dcs "$dcs" --work "$work"
wt2dcs list
```

Setup writes `settings/config.json` beside the program unless `WT2DCS_CONFIG` is set. If the program folder is read-only, it uses `%LOCALAPPDATA%\wt2dcs`. Work defaults to the adjoining `data` directory. Optional flags include `--mods` for an aircraft mods root, `--threads` for CPU workers and `--card-gb` for the graphics budget in GiB. A pair without a bundled alignment requires a new fit.

## Convert

```powershell
wt2dcs detect .\skin.zip
wt2dcs convert .\skin.zip --aircraft f86f --name "Display team"
wt2dcs convert .\skin --aircraft mig15bis
wt2dcs convert --default --aircraft f1be
```

Select a folder or ZIP containing a War Thunder skin with its model-named `.blk` and referenced textures. Detection lists matching installed War Thunder models and supported DCS keys. If several DCS keys match, choose one with `--aircraft`. The first compatible variant in the aircraft table wins unless you specify `wt` in a settings file. For default paint install high-resolution texture packs for best detail.

The result is under `liveries/<DCS unit>/<name>/` in the work folder. Existing files of the same name are replaced. Run one conversion at a time per work folder. Step timings and memory measurements go to standard error.

Painting and repair reuse projections and camera views through temporary files in the system temp folder. A large conversion can use several GB there. The files close automatically as the converter finishes each pass. If the cache cannot be written or read, the converter recomputes the missing data.

For diagnostics, set `WT2DCS_CARD` to `cpu` or to an adapter index as described in [Placement](placement.md). Leave it unset for automatic selection.

## Optional adjustments

By default the converter compares both aircraft from several angles and removes misplaced paint without adding new markings. Use `--no-repair` or `convert(..., repair=False)` to skip this step.

Pass `--settings settings.json` with a JSON object. All fields are optional. For example, this selects one model and paints a small UV rectangle on the output.

```json
{"wt":"mirage_f1c","touch":[["miragef1_common_3",[0.092,0.7265,0.15,0.7295],[182,182,182]]]}
```

`args` maps DCS argument numbers to positions. `fix` contains rows of material index, top-origin UV box, old RGB (or null for all) and new RGB. `touch` uses bottom-origin boxes. `retint`, `tint`, `flat` and `nudge` use the arrays in `compose.py`, `patches.py` and `airframes.py`.

## Python reference

```python
from wt2dcs import convert

out = convert("skin.zip", "f86f", "Display team",
              progress=lambda step, fraction: print(step, fraction))
```

The original reference requires Python 3.12, the package dependencies and CUDA. Run setup first. The function blocks and returns the first output directory as a Path. Pass `None` as the skin for default paint. A GUI can call it on a background thread.
