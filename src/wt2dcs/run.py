"""Conversion worker, isolated so CUDA and map storage are released between jobs."""
import argparse, fnmatch, glob, gzip, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
from .paths import W, GAME
import numpy as np
from PIL import Image
from . import airframes as AF, bake as B, edm_dump
from .dds import read_image
from .models import wt_model
LINE = re.compile(r'\{\s*"([^"]+)"\s*,\s*([A-Za-z_0-9]+)\s*,\s*"([^"]*)"\s*,\s*(true|false)\s*\}')
SKIP = re.compile(r"skeleton|wisp|vapor|damage|_dam\b|glass|pilot|bano|banno|light|lamp|afterburn|_af_ring|forsag|forsaz|flame|net$|parachute|k36|seat|steklo|prop_blur|blur|rotor_disk|hgu_|helmet|_char_|visor|F-15EC_", re.I)
WT_NOT = re.compile(r"glass|gunfire|enginefire|flame|afterburn|(?<!cubemap_)blur|prop_side|balloon|decal|shadow|cockpit|seat|pilot|net_|light|lamp|propmask|rottex|jet_flame|_rb\d*(_|$)|prop_circle", re.I)
NO_FIT = re.compile(r"lopast|vtulka|rotor|blade|vint|prop|tire|wheel|cockpit|helmet|hgu|pilot|gear|shassi|pylon|rail|lau|podves|gun|seat", re.I)  # DCS parts the fit ignores
T0 = time.time(); ALIGN_VER = 1  # bump when align.py or lattice.py give different results
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
def sh(cmd, logf):
    with open(logf, "w", encoding="utf-8", errors="replace") as f: r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if r.returncode: sys.exit(f"alignment failed ({r.returncode}): see {logf}\n"+open(logf, encoding="utf-8", errors="replace").read()[-1500:])

# ---------------------------------------------------------------- game data
def stock_lua(ac):
    for d in AF.stock_dirs(ac):
        for p in sorted(glob.glob(f"{d}/*/description.lua")): yield os.path.dirname(p), open(p, encoding="utf-8", errors="replace").read()
        for z in sorted(glob.glob(f"{d}/*.zip")):
            try:
                f = zipfile.ZipFile(z)
                for n in f.namelist():
                    if n.endswith("description.lua"): yield f"{z}::{os.path.dirname(n)}", f.read(n).decode("utf-8", "replace")
            except Exception: pass

def tex_index():
    c = f"{W}/dcs/texindex.json"
    if os.path.exists(c): return json.load(open(c))
    ix = {}; ok = (".dds", ".tga", ".png", ".bmp", ".jpg")
    for r in ("Bazar/Textures", "CoreMods", "Mods/aircraft", "Bazar/World/textures"):
        for d, _, fs in os.walk(f"{AF.DCS}/{r}"):
            if re.search(r"[\\/]Liveries([\\/]|$)", d, re.I): continue
            for f in fs:
                p = f"{d}/{f}".replace("\\", "/"); s, e = os.path.splitext(f.lower())
                if e in ok: ix.setdefault(s, p)
                elif e == ".zip" and re.search(r"textur", p, re.I):
                    try:
                        for n in zipfile.ZipFile(p).namelist():
                            s2, e2 = os.path.splitext(os.path.basename(n).lower())
                            if e2 in ok: ix.setdefault(s2, f"{p}::{n}")
                    except Exception: pass
    json.dump(ix, open(c, "w")); return ix

def fetch(ref, dst):
    if "::" not in ref: return ref
    z, n = ref.split("::", 1); os.makedirs(dst, exist_ok=True); o = f"{dst}/{os.path.basename(n)}"
    if not os.path.exists(o): open(o, "wb").write(zipfile.ZipFile(z).read(n))
    return o

def readable(p):
    try:
        return read_image(p).size
    except Exception as e: return None

def targets(ac, inv, D):
    """Skin textures (repainted by a stock livery on channel 0), detail textures, decals, number quads, global stock lines."""
    painted, glob_, n = {}, {}, 0
    for where, s in stock_lua(ac):
        n += 1
        for m, ch, tx, g in LINE.findall(re.sub(r"\b\w+\s*\.\.\s*(?=\")", "", s)):  # folder.."texture"
            if ch in ("0", "DIFFUSE"): painted.setdefault(m, []).append((where, tx, g))
            elif g == "true" and ch in ("ROUGHNESS_METALLIC", "2"): glob_.setdefault((m, ch), tx)
    ix = {**tex_index(), **AF.mod_textures(ac)}; num = re.compile(r"number|bort|digit|tail_?num|serial|^empty$|_signs?$", re.I); blank = [m for m, v in inv.items() if num.search(v["tex"].get("0", ""))]; doff = [m for m, v in inv.items() if num.search(v["tex"].get("3", ""))]
    ar = np.linalg.norm(np.cross(D["p"][:, 1]-D["p"][:, 0], D["p"][:, 2]-D["p"][:, 0]), axis=1)/2; area = {str(m): float(ar[(D["mat"] == i) & ~D["hid"]].sum()) for i, m in enumerate(D["mats"])}
    T, decal, note = {}, [], dict(stock_liveries=n, painted=len(painted), no_texture=[])
    for m, v in inv.items():
        if SKIP.search(m) and not (m in painted and area.get(m, 0) > 4 and re.search(r"dam", m, re.I) and not SKIP.search(re.sub(r"damaged?|_dam\b", "", m, flags=re.I))) or "0" not in v["tex"] or m in blank or area.get(m, 0) <= 0: continue
        if v.get("blending") == 1: continue  # see-through in the game: the blur discs of the Mi-8 and UH-1H rotors
        t = T.setdefault(v["tex"]["0"].lower(), dict(tex=v["tex"]["0"], materials=[], skin=False, area=0.)); t["materials"].append(m); t["skin"] |= m in painted; t["area"] += area[m]
        if "3" in v["tex"] and m not in doff and v["uvch"].get("3", 0) >= 1: decal.append(m)
    out = []
    for k, t in sorted(T.items()):
        p = fetch(ix[k], f"{W}/dcs/{ac}_stock") if k in ix else None; sz = readable(p) if p else None
        if not sz:  # shipped only inside liveries, or encrypted: any stock livery's own file for one of its materials gives the size
            for m in t["materials"]:
                for where, tx, _ in painted.get(m, []):
                    c = [f"{where}/{tx}{e}" for e in ("", ".dds", ".tga")]; q = None
                    for x in c:
                        try: q = fetch(x, f"{W}/dcs/{ac}_stock") if "::" in x else x; sz = readable(q) if os.path.exists(q) else None
                        except KeyError: sz = None
                        if sz: p = q; break
                    if sz: break
                if sz: break
        if not sz: note["no_texture"].append((t["tex"], round(t["area"], 1), t["skin"])); p, sz = None, (4096, 4096) if t["skin"] else (0, 0)
        if sz[0] == 0: continue
        # work at about 1.5 mm per texel: WT paint has 3-5 mm per pixel, finer only costs time. Never above the stock size (min 2048).
        side = 2**int(np.clip(np.rint(np.log2(np.sqrt(max(t["area"], .01)/.5)/.0015)), 10 if not t["skin"] else 11, 13)); top = max(sz[0], sz[1], 4096 if t["skin"] else 2048); side = min(side, top); k = side/max(sz)
        out.append(dict(t, out=re.sub(r"[^A-Za-z0-9_]+", "_", t["tex"]), stock=p, w=int(sz[0]*k), h=int(sz[1]*k)))
    return out, sorted(set(decal)), [[m, ch, tx] for (m, ch), tx in glob_.items()], blank, doff, note

def split(tg, D):
    """One texture per side where a model shares one between materials: the P-51 wings are two materials on one file, so a roundel that
    War Thunder has on one wing only came out on both. Materials whose texels overlap get files of their own (at most four)."""
    ix = {str(m): i for i, m in enumerate(D["mats"])}; out = []; ar = np.linalg.norm(np.cross(D["p"][:, 1]-D["p"][:, 0], D["p"][:, 2]-D["p"][:, 0]), axis=1)/2; area = lambda m: float(ar[(D["mat"] == ix[m]) & ~D["hid"]].sum())
    for t in tg:
        ms = [m for m in t["materials"] if m in ix]
        if not t["skin"] or len(ms) < 2: out.append(t); continue
        sel = np.flatnonzero(np.isin(D["mat"], [ix[m] for m in ms]) & np.isfinite(D["uv"]).all((1, 2))); wk = B.weak(D, sel, "uv"); sel = sel[~wk[sel]]; cov = {m: B.raster(D["uv"], sel[D["mat"][sel] == ix[m]], 1024, 1024)[0] >= 0 for m in ms}; grp = []
        for m in sorted(ms, key=lambda m: -cov[m].sum()):
            tiny = cov[m].mean() < .003
            g = next((g for g in grp if (g[1] & cov[m]).sum() <= .05*max(cov[m].sum(), 1)), None) or (min(grp, key=lambda g: (g[1] & cov[m]).sum()) if grp and (len(grp) >= 4 or tiny and area(m) < .004) else None)
            if g: g[0].append(m); g[1] |= cov[m]; g[2] &= tiny
            else: grp.append([[m], cov[m].copy(), tiny])  # tiny: the F-16's number patch, 200 cm2 of the other side's colour in the middle of the fuselage; half the size is enough
        rest = [m for m in t["materials"] if m not in ix]
        out += [dict(t, materials=g[0]+(rest if i == 0 else []), out=t["out"]+("" if i == 0 else "__"+"bcd"[i-1]), **(dict(w=t["w"]//2, h=t["h"]//2) if i and g[2] else {})) for i, g in enumerate(grp)]
    return out

# ---------------------------------------------------------------- WT side
def wt_tex(mtl):
    cur, t = None, {}
    for ln in open(mtl, encoding="utf-8", errors="replace"):
        if ln.startswith("newmtl "): cur = ln[7:].strip()
        elif ln.strip().startswith("map_Kd") and cur: t.setdefault(cur, os.path.splitext(os.path.basename(ln.split()[-1]))[0])
    return t

def rules(skin):
    r = {}; files = {f.lower(): f"{skin}/{f}" for f in os.listdir(skin)}
    for b in sorted(glob.glob(f"{glob.escape(skin)}/*.blk")):
        for fr, to in re.findall(r'from:t\s*=\s*"([^"]+)"\s*;?\s*to:t\s*=\s*"([^"]+)"', open(b, encoding="utf-8", errors="replace").read()):
            if to.lower() in files: r.setdefault(fr.lower(), files[to.lower()])
    return r

def decode(src, out, i, fix=()):
    """The skin file as npy, keyed by its content: a replaced skin must not reuse an old decode. fix: [[material number, [u0, v0, u1, v1] from the
    top left, colour (null: all of the box), new colour]]: what the author left under a part that DCS does not have (a black box under the conformal tank)."""
    fix = [q for q in fix if q[0] == i]; st = os.stat(src); k = hashlib.sha1((f"{src}|{st.st_size}|{st.st_mtime_ns}"+(json.dumps(fix) if fix else "")).encode()).hexdigest()[:10]; d = f"{out}/wt_{i}_{k}.npy"
    if not os.path.exists(d):
        for o in glob.glob(f"{out}/wt_{i}_*.npy"): os.remove(o)
        a = np.asarray(read_image(src).convert("RGB"))
        for _, (u0, v0, u1, v1), old, new in fix:
            a = np.array(a); H, W_ = a.shape[:2]; c = a[int(v0*H):int(v1*H), int(u0*W_):int(u1*W_)]; on = np.abs(c.astype(int)-old).max(2) < 14 if old else np.ones(c.shape[:2], bool); c[on] = new; log(f"fix: {int(on.sum())} pixels of texture {i}")
        np.save(d, a)
    return d

def default_textures(names):
    """The game's own diffuse textures for a WT model, in the best resolution installed (wt2dcs/wttex.py): name -> png."""
    from . import wttex
    out = f"{W}/wt_default_uhq"; os.makedirs(out, exist_ok=True); T = None; r = {}
    for n in names:
        if os.path.basename(n) != n or ":" in n:
            raise ValueError("Invalid texture name in game data")
        p = f"{out}/{n.rstrip('*').lower()}.png"
        if not os.path.exists(p):
            T = T or wttex.Textures(GAME, cache=f"{W}/wt")
            if not T.find(n): log(f"no texture called {n}"); continue
            Image.fromarray(T.read(n)[..., :3]).save(p+".part.png", compress_level=1); os.replace(p+".part.png", p); q = T.info(n); log(f"default texture {n}: {q['width']} x {q['height']}{', skipped '+str(q['skipped']) if q.get('skipped') else ''}")
        r[n] = p
    return r

# ---------------------------------------------------------------- main
def step(label, fraction):
    print("WT2DCS", fraction, label, flush=True)


def main():
    a = argparse.Namespace(**json.load(sys.stdin))
    from .config import repair_model, check_card
    import torch
    check_card(torch.cuda)
    step("Checking LaMa repair model", .05)
    repair_model(W)
    ac, unit = a.dcs, a.wt
    A = AF.AIRFRAMES[ac]
    rl = rules(a.skin) if a.skin else {}
    step("DCS mesh", .1)
    pose = a.args if a.args else A.get("args", {}); dump = f"{W}/dcs/{ac}.npz"; os.makedirs(f"{W}/dcs", exist_ok=True)
    ij = json.load(open(f"{W}/dcs/{ac}_inv.json", encoding="utf-8")) if os.path.exists(f"{W}/dcs/{ac}_inv.json") else {}
    if not os.path.exists(dump) or ij.get("args", {}) != pose or ij.get("note", {}).get("ver") != edm_dump.VER or ij["note"].get("ghost") != edm_dump.GHOST.pattern and any(edm_dump.GHOST.search(m) for m in ij["mats"]): log("dump", edm_dump.dump(AF.edm(ac), dump, pose))
    D = B.dcs(dump); inv = json.load(open(f"{W}/dcs/{ac}_inv.json", encoding="utf-8"))["mats"]; tg, decal, glob_, blank, doff, note = targets(ac, inv, D); tg = split(tg, D); skin_t = [t for t in tg if t["skin"]]
    log(f"DCS {ac}: {len(D['p'])} tris; skin", [(t["out"], t["w"], t["h"], round(t["area"], 1)) for t in skin_t], "| detail", [t["out"] for t in tg if not t["skin"]], "|", note)
    if not skin_t: sys.exit("no skin texture found")
    step("War Thunder mesh", 0.2)
    npz, mtl = wt_model(unit); wt = wt_tex(mtl); wmats = [m for m in wt if not WT_NOT.search(m)]; src = {}
    if a.default: d = default_textures(sorted({wt[m] for m in wmats})); src = {m: d[wt[m]] for m in wmats if wt[m] in d}
    else: src = {m: f for m in wmats for f in [next((p for fr, p in rl.items() if fnmatch.fnmatch(wt[m].lower(), fr) or wt[m].lower() == fr.rstrip("*")), None)] if f and not re.search(r"_n\.\w+$", f) and not (os.path.isfile(f) and not os.path.getsize(f))}  # an author published an empty file
    log(f"WT {unit}: {len(wmats)} materials, painted by the skin:", {m: os.path.basename(f) for m, f in src.items()});
    if not src and a.default: sys.exit(f"No installed diffuse textures found for {unit}. Check the War Thunder texture packs.")
    if not src: sys.exit(f"the skin repaints nothing on {unit}; its rules: {list(rl)[:12]}; textures: {sorted(set(wt.values()))[:20]}")
    q = np.load(npz); vq = q["v"][q["f"]]; aq = np.bincount(q["fmat"], np.linalg.norm(np.cross(vq[:, 1]-vq[:, 0], vq[:, 2]-vq[:, 0]), axis=1), len(q["mats"])); nq = [str(m) for m in q["mats"]]; ar = lambda s: sum(aq[nq.index(m)] for m in s if m in nq)
    if ar(src) < .25*ar(wmats): sys.exit(f"the skin repaints only {ar(src)/max(ar(wmats), 1e-9):.0%} of {unit}: pylons, not the aircraft?")  # J-11A skins given to the su_27 came out in stock paint and were called OK
    step("Alignment", 0.25)
    pair = f"{W}/pair/{unit}__{ac}"
    os.makedirs(f"{pair}/maps", exist_ok=True); wj = f"{pair}/wt_mats.json"; old = json.load(open(wj)) if os.path.exists(wj) else None
    if old != wmats: json.dump(wmats, open(wj, "w"))  # every WT material of the model, whatever this skin repaints
    al = f"{pair}/align.json"; alv = f"{pair}/align.ver"; sm = sorted({m for t in skin_t for m in t["materials"]}); am = sorted({m for t in tg for m in t["materials"]}); main_wt = [m for m in wmats if m in src and not (A.get("fit_not") and re.search(A["fit_not"], m, re.I))]; main_wt = [m for m in main_wt if not re.search(r"inter?r?ior|inside|cockpit|iterr", m, re.I)] or main_wt  # a cabin's inside is no skin: 48 m2 of it pulled the UH-1D off the hull
    key = lambda code: hashlib.sha1(b"".join([code]+[np.ascontiguousarray(D[x]).tobytes() for x in ("p", "mat", "hid")]+["|".join(wmats).encode()])).hexdigest()[:12]
    want = key(f"align {ALIGN_VER}{A.get('align', '')}{A.get('fit_not', '')}".encode())
    if not os.path.exists(al) or not os.path.exists(alv) or open(alv).read() != want:  # the fit that comes with the program, looked at and approved, if both models still are what it was made for
        gz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fits", f"{unit}__{ac}.json.gz")
        if os.path.exists(gz):
            q = json.loads(gzip.open(gz).read()); n = q.pop("made_for"); have = [len(D["mat"]), len(np.load(npz)["fmat"])]
            if all(abs(a-b) < .12*b for a, b in zip(have, n)): json.dump(q, open(al, "w", encoding="utf-8")); open(alv, "w").write(want); log("align: the fit that comes with the program")
            else: log(f"align: a model has changed ({n} -> {have} triangles), fitting again")
    if A.get("align_from") and os.path.exists(f"{W}/pair/{unit}__{A['align_from']}/align.json") and (not os.path.exists(al) or not os.path.exists(alv) or open(alv).read() != want):  # the same mesh in another version of the aircraft: one fit for both
        q = json.load(open(f"{W}/pair/{unit}__{A['align_from']}/align.json")); [q.pop(x, None) for x in ("outline", "relief", "drop", "nudge")]; json.dump(q, open(al, "w", encoding="utf-8"), indent=1); open(alv, "w").write(want); log(f"align: taken from {A['align_from']}")
    if not os.path.exists(al) or not os.path.exists(alv) or open(alv).read() != want: sh([sys.executable, "-m", "wt2dcs.align", dump, npz, al, "--parts", "--dcs-mats", ",".join([m for m in sm if not NO_FIT.search(m)] or sm), "--part-dcs-mats", ",".join(am), "--wt-mats", ",".join(main_wt)], f"{pair}/align.log"); open(alv, "w").write(want)
    AL = json.load(open(al)); log(f"align: scale {AL['scale']:.4f}, surface distance p50 {AL['p50_mm']:.1f} p90 {AL['p90_mm']:.1f} mm, after the warp {AL['back_p50_mm']:.1f} / {AL['back_p90_mm']:.1f} mm, parts {len(AL.get('part_xf', {}))}")
    if AL["back_p50_mm"] > 60: os.remove(alv); sys.exit(f"alignment failed: the skins are {AL['back_p50_mm']:.0f} mm apart (median); see {pair}/align.log")
    step("Outline", 0.35)
    from . import outline as OL; olf, olv = f"{pair}/outline.npz", f"{pair}/outline.ver"; owant = f"{OL.VER} {open(alv).read()}"
    if AL.get("outline") != olf or not os.path.exists(olf) or not os.path.exists(olv) or open(olv).read() != owant:
        AL.pop("outline", None); ms = [m for m in am if not NO_FIT.search(m)]; ds = np.flatnonzero(np.isin(D["mat"], [i for i, m in enumerate(D["mats"]) if str(m) in ms]) & ~D["hid"]); R = B.WT(npz, wmats, AL)
        with open(f"{pair}/outline.log", "w", encoding="utf-8") as lg: sh_ = OL.build(D, R, ds, log=lambda *q: print(*q, file=lg, flush=True))
        OL.save(olf, sh_); AL["outline"] = olf; json.dump(AL, open(al, "w", encoding="utf-8"), indent=1); open(olv, "w").write(owant); log(f"outline: {len(sh_)} thin parts moved edge to edge")
    from . import relief as RL; rlf, rlv = f"{pair}/relief.npz", f"{pair}/relief.ver"; rwant = f"{RL.VER} {owant}"
    if AL.get("relief") != rlf or not os.path.exists(rlf) or not os.path.exists(rlv) or open(rlv).read() != rwant:
        AL.pop("relief", None); ms = [m for m in am if not NO_FIT.search(m)]; ds = np.flatnonzero(np.isin(D["mat"], [i for i, m in enumerate(D["mats"]) if str(m) in ms]) & ~D["hid"]); R = B.WT(npz, wmats, AL)
        with open(f"{pair}/relief.log", "w", encoding="utf-8") as lg: rs_ = RL.build(D, R, ds, log=lambda *q: print(*q, file=lg, flush=True))
        RL.save(rlf, rs_); AL["relief"] = rlf; json.dump(AL, open(al, "w", encoding="utf-8"), indent=1); open(rlv, "w").write(rwant); log(f"relief: raised parts paired on {len(rs_)} sheet sides")
    if AL.get("drop") != AF.DROP.get(os.path.basename(pair)): AL.pop("drop", None); AL.update({"drop": AF.DROP[os.path.basename(pair)]} if os.path.basename(pair) in AF.DROP else {}); json.dump(AL, open(al, "w", encoding="utf-8"), indent=1)
    nu = AF.NUDGE.get(os.path.basename(pair), [])+json.loads(os.environ.get("WT2DCS_NUDGE") or "[]")  # the second: for one livery (livery settings)
    if (AL.get("nudge") or []) != nu: AL.pop("nudge", None); AL.update({"nudge": nu} if nu else {}); json.dump(AL, open(al, "w", encoding="utf-8"), indent=1)
    step("Projection", 0.4)
    bv = f"{pair}/bake.ver"; want = f"{B.VER} {hashlib.sha1(b''.join(np.ascontiguousarray(D[x]).tobytes() for x in ('p', 'uv', 'mat', 'hid'))+json.dumps([wmats]+[[t['out'], t['materials'], t['w']] for t in tg]).encode()).hexdigest()[:10]} {os.path.getmtime(al):.0f}"
    if not os.path.exists(bv) or open(bv).read() != want: [os.remove(f) for f in glob.glob(f"{pair}/maps/*")+glob.glob(f"{pair}/open.npy")]; open(bv, "w").write(want)  # maps from older bake rules, dump or alignment
    geo = f"{pair}/geo.npz"; GE = [np.load(geo)] if os.path.exists(geo) else []; GE = GE if GE and str(GE[0]["key"]) == want else []; made_R = []  # the moved model as the painter needs it: 10 s to make
    def model():
        if not made_R: R = B.WT(npz, wmats, AL); made_R.extend((R, R.open(f"{pair}/open.npy"), B.scene(R.p)))
        return made_R
    mi = {str(m): i for i, m in enumerate(D["mats"])}; made = 0; seen = {}
    def one(name, mats, w, h, uvk, g):
        nonlocal made; p = f"{pair}/maps/{name}_map.npz"
        if os.path.exists(p): return
        k = np.isin(D["mat"], [mi[m] for m in mats if m in mi]) & np.isfinite(D[uvk]).all((1, 2))
        if uvk == "uv1": q = D[uvk].reshape(len(k), -1); k &= (np.nan_to_num(q, nan=9).min(1) > -.01) & (np.nan_to_num(q, nan=9).max(1) < 1.01)
        if g is not None: k &= D["grp"] == g
        if not k.any(): return
        if g is not None and (name[:-3], uvk) not in seen: ka = np.isin(D["mat"], [mi[m] for m in mats if m in mi]) & np.isfinite(D[uvk]).all((1, 2)); ka = np.flatnonzero(ka); wk = B.weak(D, ka, uvk); seen.clear(); seen[(name[:-3], uvk)] = B.shown_texels(D, ka, uvk, w, h, wk), wk; n = int((wk[ka] & ~D["hid"][ka]).sum()); n and log(f"  {name[:-3]}: {n} stretched triangles give way")
        sh_, wk = seen.get((name[:-3], uvk), (None, None))
        R, _, S = model(); m = B.bake(D, np.flatnonzero(k), uvk, w, h, R, S, shown=sh_, wk=wk); np.savez(p[:-4]+".part.npz", **m); os.replace(p[:-4]+".part.npz", p); made += 1; log(f"  map {name}: {len(m['px'])/w/h*100:.0f}% covered, {np.mean(m['wt'] >= 0)*100:.0f}% hit")
    for t in tg:
        if t["skin"]: [one(f"{t['out']}_{g}", t["materials"], t["w"], t["h"], "uv", i) for i, g in enumerate(B.GROUPS)]
        else: one(t["out"], t["materials"], t["w"], t["h"], "uv", None)
    if decal: [one(f"decal_{g}", decal, 4096, 4096, "uv1", i) for i, g in enumerate(B.GROUPS)]
    if not GE: R, op, _ = model(); np.savez(geo+".part.npz", key=want, p=R.p.astype(np.float32), uv=R.uv.astype(np.float32), n=R.n.astype(np.float32), id=R.id, grp=R.grp, grps=np.array(R.grps), open=op.astype(np.float32)); os.replace(geo+".part.npz", geo); GE = [np.load(geo)]; del R, op, _
    log(f"maps ready ({made} new)"); made_R.clear(); seen.clear(); D.pop("scene", None)
    step("Paint", 0.6)
    sk = f"{W}/skin/{re.sub(r'[^A-Za-z0-9_.-]+', '_', a.name)}__{ac}"; os.makedirs(sk, exist_ok=True); tex = {str(i): decode(src[m], sk, i, a.fix if a.fix else ()) if m in src else "stock" for i, m in enumerate(wmats)}
    from . import compose as C, paint as P
    G = B.Geo(D, GE[0], dump, A.get("inside")); D.clear(); GE.clear(); C.LOAD = lambda p, **k: B.expand(p, G, **k); has = any(os.path.exists(f"{pair}/maps/decal_{g}_map.npz") for g in B.GROUPS)
    cfg = dict(dump=dump, maps=f"{pair}/maps", out=sk, tex=tex, stores=[i for i, m in enumerate(wmats) if m not in src and B.STORE.search(m)], samples=3000000, stock_nozzles=A.get("stock_nozzles", False), stock_objects=A.get("stock_objects"), stock_tip=A.get("stock_tip"), plain_objects=A.get("plain_objects"), plain_light=A.get("plain_light"), racks=A.get("racks"), edge_lines=A.get("edge_lines", False), nozzle_aft=A.get("nozzle_aft"), nozzle_tex=A.get("nozzle_tex"), tint=A.get("tint"), flat=A.get("flat"), textures=[dict(name=t["out"], materials=t["materials"], stock=t["stock"]) for t in skin_t], decal=dict(name="decal", materials=decal) if decal and has else None)
    cut = {m for m, v in inv.items() if v.get("blending") == 2}  # texels with alpha 0 are holes there (nets of the Ka-50, the AH-64's tail boom)
    def holes(t):
        s = next((x["stock"] for x in tg if f"wt_{x['out']}" == t["file"]), None)
        if t.get("channel") or not s or not cut & set(t["materials"]): return None
        q = read_image(s); return q.convert("RGBA").getchannel("A") if q.mode in ("RGBA", "LA", "PA") else None
    def picture(t, im=None):
        im = im or Image.open(t["src"]); a = holes(t)
        if a is not None: im = im.convert("RGB"); im.putalpha(a.resize(im.size, Image.BILINEAR)); return im
        return im.convert("RGBA" if t.get("channel") == 3 else "RGB")
    from .dds import Press, write_dds_bc7
    from concurrent.futures import ThreadPoolExecutor
    press, later, sent = Press(), ThreadPoolExecutor(1), {}; first = f"{W}/liveries/{A['unit'][0]}/{a.name}"; os.makedirs(first, exist_ok=True)
    def send(t):  # compressed while the next texture is painted
        if t["file"] not in sent: sent[t["file"]] = later.submit(lambda: write_dds_bc7(picture(t), f"{first}/{t['file']}.dds", press))
    def saved(path, pic):
        def work():
            im = Image.fromarray(pic); im.save(path, compress_level=1); [write_dds_bc7(picture(t, im), f"{first}/{t['file']}.dds", press) for t in liv if os.path.normpath(t["src"]) == os.path.normpath(path)]
        for t in liv:
            if os.path.normpath(t["src"]) == os.path.normpath(path): sent[t["file"]] = later.submit(work); return
        Image.fromarray(pic).save(path, compress_level=1)
    liv = [dict(src=f"{sk}/{t['out']}.png", file=f"wt_{t['out']}", materials=t["materials"]) for t in skin_t]
    # Decal selection can repaint an early texture. Only compress immutable pictures.
    C.SAVED = None if a.repair or cfg["decal"] else saved
    json.dump(cfg, open(f"{sk}/compose.json", "w"), indent=1)
    painted = cfg.copy()
    C.main(painted)  # prepare replaces tex with this run's cleaned WT paths
    log("composed")
    step("Detail textures", 0.9)
    if cfg["decal"]: liv.append(dict(src=f"{sk}/decal.png", file="wt_decal", channel=3, materials=decal))
    def detail(t):  # tight matches only, the rest stays stock
        p = f"{pair}/maps/{t['out']}_map.npz"
        if t["skin"] or not t["stock"] or not os.path.exists(p): return
        m = C.LOAD(p); ok = P.valid_mask(m, .03, .8); done = torch.zeros_like(ok); st = P.park(P.load_rgb(t["stock"], tuple(ok.shape))); out = P.park(st)
        for i, f in tex.items():
            s = torch.nonzero((ok & (m["wtid"] == int(i))[m["row"]]).ravel()).ravel()
            if f != "stock" and len(s): out.reshape(-1, 3)[P.gp.host(s)] = P.gp.host(P.gp.look(P.on_card(C.wt_texture(f)), m["wtuv"][m["row"].ravel()[s]])); done.view(-1)[s] = True
        share = float((done & m["cover"]).sum()/max(m["cover"].sum(), 1)); log(f"  detail {t['out']}: {share*100:.0f}% from the skin")
        alpha = read_image(t["stock"]).mode in ("RGBA", "LA", "PA") and not (all(not inv[x].get("blending") for x in t["materials"]) and re.search(C.RACK, " ".join(t["materials"]), re.I))  # opaque pylons (Su-33, J-11A) are painted all the same
        rk = C.racks(cfg, dict(name=t["out"], materials=t["materials"]), out, st) if not alpha else np.zeros(1, bool)
        if share < .02 and not rk.any() or alpha: return  # nothing to change, or a texture whose alpha matters
        Image.fromarray((np.clip(out, 0, 1)*255+.5).astype(np.uint8)).save(f"{sk}/{t['out']}.png"); liv.append(dict(src=f"{sk}/{t['out']}.png", file=f"wt_{t['out']}", materials=t["materials"]))
    for t in tg:
        detail(t)
    if a.repair:
        step("Repair", .93)
        C.LOAD = None
        del G
        try:
            P.release()
            from .repair import repair
            repair(painted, geo, wmats, blank, log)
            P.gp.trim()
        except Exception as exc:
            log(f"Repair skipped ({type(exc).__name__}): {exc}")
    [send(t) for t in liv]; [f.result() for f in sent.values()]; later.shutdown(); press.close()
    step("Livery", 0.98)
    for un in A["unit"]:
        d = f"{W}/liveries/{un}/{a.name}"; os.makedirs(d, exist_ok=True); L = ["livery = {"]
        for t in liv:
            if d != first: shutil.copy(f"{first}/{t['file']}.dds", f"{d}/{t['file']}.dds")
            L += [f'\t{{"{m}", {t.get("channel", 0)}, "{t["file"]}", false}};' for m in t["materials"]]
        L += [f'\t{{"{m}", 3, "empty", true}};' for m in sorted(set(doff+([] if cfg["decal"] else decal)))]+[f'\t{{"{m}", 0, "empty", true}};' for m in blank]+[f'\t{{"{m}", {ch}, "{tx}", true}};' for m, ch, tx in glob_]+["}", f'name = "{a.name}"', ""]
        open(f"{d}/description.lua", "wb").write("\r\n".join(L).encode("utf-8"))
    json.dump(dict(dir=f"{W}/liveries/{A['unit'][0]}/{a.name}", name=a.name, textures=liv, blank=blank, decals_off=doff, ac=ac, unit=unit, pair=f"{unit}__{ac}", dump=dump, tex=tex, wt_mats=wmats, note=note), open(f"{sk}/livery.json", "w", encoding="utf-8"), indent=1); log("staged", f"{W}/liveries/{A['unit'][0]}/{a.name}")


if __name__ == "__main__":
    try:
        main()
        if os.name == "nt":
            from .mem import end
            end()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
