import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile
from . import convert, detect, files, config


def main():
    parser = argparse.ArgumentParser(prog="wt2dcs")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup")
    for key in ("game", "dcs", "work", "mods"):
        setup.add_argument("--" + key, type=Path, required=key in ("game", "dcs"), default=argparse.SUPPRESS)
    setup.add_argument("--threads", type=int, default=argparse.SUPPRESS)
    setup.add_argument("--card-gb", type=float, default=argparse.SUPPRESS)
    sub.add_parser("list")
    sub.add_parser("detect").add_argument("skin", type=Path)
    run = sub.add_parser("convert")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("skin", nargs="?", type=Path)
    src.add_argument("--default", action="store_true")
    run.add_argument("--aircraft")
    run.add_argument("--name")
    run.add_argument("--settings", type=Path)
    run.add_argument("--no-repair", dest="repair", action="store_false", help="Skip the final comparison and paint repair")
    args = vars(parser.parse_args())
    cmd = args.pop("command")
    try:
        if cmd == "setup":
            config.setup(**args)
            return
        config.load()
        if cmd == "list":
            from .airframes import AIRFRAMES, edm
            from .models import units
            for key, a in AIRFRAMES.items():
                model_path = edm(key)
                installed = "installed" if model_path and Path(model_path).is_file() else "missing"
                print(key, installed, ", ".join(n for n in a["wt"] if n in units()) or "no WT model", sep="\t")
        elif cmd == "detect":
            for unit, keys in detect(files(args["skin"])).items():
                print(unit, ", ".join(keys) or "no DCS match", sep="\t")
        else:
            if args.pop("default") and not args["aircraft"]:
                parser.error("--default requires --aircraft")
            print(convert(**args, progress=lambda step, done: print(f"{done:4.0%} {step}", flush=True)))
    except (ValueError, OSError, RuntimeError, BadZipFile, KeyError) as e:
        sys.exit(f"wt2dcs: {e}")


if __name__ == "__main__":
    main()
