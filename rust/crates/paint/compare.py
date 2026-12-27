"""Unpack reference arrays and DDS into a scratch folder. No projection or composition here."""
import json, os, re, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[3]/"src"))
from wt2dcs.dds import read_image
cv2.setNumThreads(3)
root=Path(os.environ["WT2DCS_REF"])
ac=sys.argv[1]
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
sk=next((root/"skin").glob("*__"+ac))
cfg=json.loads((sk/"compose.json").read_text())
pair=Path(cfg["maps"]).parent
unit=pair.name.split("__")[0]
dcs=Path(cfg["dump"])
def write(name,arr,kind):
    np.ascontiguousarray(arr,dtype=kind).tofile(out/name)
def dump(prefix,z,spec):
    for item in spec.split():
        key,ty=item.split(":")
        write(prefix+key,z[key],ty)
def compare():
    for path in sorted(sk.glob("*.png")):
        key=path.stem
        if "_clean" not in key and not (out/(key+".raw")).exists():
            print(key,"missing")
            continue
        if not (out/(key+".raw")).exists(): continue
        ref=np.asarray(Image.open(path))
        got=np.memmap(out/(key+".raw"),dtype="u1",mode="r",shape=ref.shape)
        diff=np.zeros(ref.shape[:2],np.uint8)
        for y in range(0,len(diff),128):
            sl=slice(y,y+128)
            delta=np.abs(ref[sl].astype("i2")-got[sl])
            diff[sl]=delta.max(axis=2) if ref.ndim>2 else delta
        err=(diff>8).mean()*100
        alpha=(got[:,:,3]!=ref[:,:,3]).mean()*100 if ref.ndim==3 and ref.shape[2]==4 else 0.
        print(key,"%.5f%% >8  %.5f%% alpha diff  mean max %.3f"%(err,alpha,diff.mean()),flush=True)
        if key.endswith("_mask"):continue
        def small(p):
            im=Image.fromarray(np.asarray(p))
            im.thumbnail((580,580))
            return im.convert("RGB")
        a,b=small(ref),small(got)
        heat=np.zeros((*diff.shape,3),np.uint8)
        heat[diff>8]=[255,63,30]
        h=small(heat)
        view=Image.new("RGB",(a.width*3,a.height))
        for j,v in enumerate((a,b,h)):view.paste(v,(j*a.width,0))
        view.save(out/(key+"_compare.png"))
        if err>=.2 or alpha>.1:Image.fromarray(heat).save(out/(key+"_diff.png"))
if len(sys.argv)>3:
    compare()
    sys.exit()
frame=json.loads((Path(__file__).resolve().parents[1]/"dcs-read/src/airframes.json").read_text(encoding="utf8"))["frames"][ac]
d=dict(np.load(dcs))
geo=dict(np.load(pair/"geo.npz"))
wt=dict(np.load(root/"wt"/(unit+".npz"),allow_pickle=True))
wm=json.loads((pair/"wt_mats.json").read_text())
placed=np.load(pair/"placed.npy")
al=json.loads((pair/"align.json").read_text())
sky_file=root/"wt"/(unit+".sky.npy")
# Some frames never need the exposure cache. Others write it as late as racks.
if not sky_file.exists() and not (sk/"compose_report.json").exists():
    raise SystemExit("Wait for reference composition before unpacking WT exposure")
sky=np.load(sky_file) if sky_file.exists() else np.ones(len(wt["f"]))
if sky.shape != (len(wt["f"]),):
    raise ValueError("WT exposure count must match the source triangles")
names={}
for prefix,z in (("d",d),("w",geo),("b",wt)):
    names[prefix]=[list(map(str,d["mats"] if prefix=="d" else wm)),list(map(str,z["objs" if prefix=="d" else "grps"]))]
dump("d",d,"p:f4 uv:f4 uv1:f4 mat:u2 obj:u4 hid:u1")
dump("w",geo,"p:f4 uv:f4 n:f4 id:u2 grp:u4 open:f4")
dump("",np.load(dcs.with_suffix(".hdist_cloud.npz")),"S:f4 hd:f4")
surf=np.load(dcs.with_suffix(".surf.npz"))
write("group",surf["grp"],"u1")
write("sal",surf["sal"]*np.load(dcs.with_suffix(".seen.npy")),"f4")
write("ctl",d["ctl"],"u1")
write("inside",np.array([bool(frame.get("inside") and re.search(frame["inside"],str(q))) for q in geo["grps"]])[geo["grp"]],"u1")
write("bp",placed[wt["f"]],"f4")
write("buv",wt["vt"][wt["ft"]],"f4")
write("bid",np.array([wm.index(n) if n in wm else 65535 for n in wt["mats"]])[wt["fmat"]],"u2")
write("bgrp",wt["fgrp"],"u4")
write("bmoved",np.array([g in al.get("part_xf",{}) for g in wt["grps"]])[wt["fgrp"]],"u1")
write("buried",sky<.45,"u1")
shapes={}
for k,src in cfg["tex"].items():
    if src=="stock":continue
    img=np.load(src,mmap_mode="r") if src.endswith(".npy") else np.asarray(read_image(src))
    h,w=img.shape[:2];q=max(1,-(-2048//w)); shapes[k]=[w,h]
    write(k+"rgb",img[...,:3],"u1")
    for a in ["hinge","attached"]:
        labels=np.load(pair/(a+"_islands.npz"))["labels"][int(k)]
        write(k+a,labels,"u2")
    for name in (pair.glob("partcover_"+k+"_*.png")):
        cover=np.asarray(Image.open(name))
        if cover.shape==(h*q,w*q):write(k+"cover",cover,"u1")
        if cover.shape==(2048,2048):write(k+"base",cover,"u1")
inv=json.loads(dcs.with_name(ac+"_inv.json").read_text())["mats"]
stocks={t["name"]:t["stock"] for t in cfg["textures"]}
index_path=dcs.parent/"texindex.json"
index=json.loads(index_path.read_text()) if index_path.exists() else {}
details=[]
for path in sorted((pair/"maps").glob("*_map.npz")):
    key=path.stem[:-4];m=np.load(path)
    h,w=map(int,m["shape"]);shapes[key]=[w,h]
    dump(key,m,"px:u4 tri:u4 b:u2 wt:i4 w:u2")
    for name,ty in (("oi","u4"),("ov","f4"),("sure","u4")):write(key+name,m.get(name,[]),ty)
    margin=path.with_suffix(".rim.npy")
    write(key+"rim",np.load(margin).T if margin.exists() else [],"u4")
    if key.endswith(("_LU","_LL","_RU","_RL")):k=key[:-3]
    else:
        k=key
        materials=[n for n,v in inv.items() if re.sub(r"[^A-Za-z0-9_]+","_",v["tex"].get("0","").lower())==k.lower()]
        mats=list((dcs.parent/(ac+"_stock")).glob("*"))
        st=next((x for x in mats if re.sub(r"[^A-Za-z0-9_]+","_",x.stem.lower())==k.lower()),None)
        if materials and not st:
            ref=index.get(inv[materials[0]]["tex"]["0"].lower())
            if ref and "::" not in ref and Path(ref).is_file():st=Path(ref)
        if not materials or not st:continue
        im=read_image(st)
        details.append(dict(name=k,materials=materials,alpha=im.mode in ("RGBA","LA","PA"),opaque=not any(inv[n].get("blending") for n in materials)))
        stocks[k]=str(st)
    if stocks.get(k) and not (out/(k+"stock")).exists():
        im=np.asarray(read_image(stocks[k]).convert("RGB"))
        if im.shape[:2]!=(h,w):im=cv2.resize(im,(w,h))
        write(k+"stock",im,"u1")
cfg.update(details=details)
(out/"fixture.json").write_text(json.dumps([names,shapes,cfg]))
print(ac,len(shapes),"maps and sources",flush=True)
