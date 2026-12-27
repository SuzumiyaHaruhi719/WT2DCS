"""Prepare byte fixtures in a scratch folder. WT2DCS_REF is the directory containing skin, look3 and look4."""
import json, os, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(2)
root = Path(os.environ['WT2DCS_REF'])
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'src/wt2dcs'))
import judge

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def labels():
    src = root/'look3'
    result = []
    for tag, i in read(src/'sheets.json'):
        name = f'{tag}_{i}.png'
        q = read(src/f'{tag}.json')[i]
        f = judge.features(cv2.imread(str(src/name))[...,::-1], q)
        result.append([name, q, list(f.values()), judge.chance(f), judge.accept(f)])
    Path('labels.json').write_text(json.dumps(result, default=float))

def generate(tag):
    sk = root/'skin'/tag
    c, lv = read(sk/'compose.json'), read(sk/'livery.json')
    dest = Path(tag)
    dest.mkdir(exist_ok=True)
    def save(name, data):
        data.tofile(dest/name)
        return name
    def mesh(name, path, mats, ids, groups):
        z = np.load(path)
        for key in ['p','uv','uv1',ids,groups,'hid']:
            if key in z:
                dtype = {ids:'u2',groups:'u4','hid':'u1'}.get(key,'f4')
                save(name+{ids:'mat',groups:'part'}.get(key,key), z[key].astype(dtype,copy=False))
        return dict(mats=mats or z['mats'].tolist(), parts=z[groups+'s'].tolist())
    def picture(name, a):
        h,w = a.shape[:2]
        return [save(name,a),w,h]
    def before(name):
        path = root/'look/old'/tag/(name+'.png')
        return path if path.exists() else sk/(name+'.png')
    def painted(name):
        return picture(name,cv2.imread(str(before(name)))[...,::-1].copy())
    dcs = mesh('d',c['dump'],None,'mat','obj')
    wt = mesh('w',root/'pair'/lv['pair']/'geo.npz',lv['wt_mats'],'id','grp')
    pics, stocks = [], []
    for t in c['textures']:
        name = t['name']
        if not before(name).exists(): continue
        pics.append((painted(name),t['materials']))
        p = t.get('stock')
        if not p: stocks.append(None)
        else:
            rgb = np.load(p,mmap_mode='r')[...,:3] if p.endswith('.npy') else np.asarray(Image.open(p).convert('RGB'))
            stocks.append(picture(name+'.stock',rgb))
            del rgb
    if c.get('decal') and before('decal').exists():
        pics.append((painted('decal'),c['decal']['materials']))
        save('alpha',cv2.imread(str(before('decal')),-1)[...,3])
        stocks.append(None)
    paints = []
    for i,p in c['tex'].items():
        if p=='stock': continue
        q = sk/f'wt_{i}_clean.png'
        paints.append((picture('wt'+i,cv2.imread(str(q))[...,::-1].copy() if q.exists() else np.load(p,mmap_mode='r')[...,:3]),int(i)))
    (dest/'scene.json').write_text(json.dumps(dict(wt=wt,dcs=dcs,paints=paints,pics=pics,stocks=stocks,blank=lv.get('blank',[]))))
    print(tag,flush=True)

for tag in sys.argv[1:]:
    if tag=='labels': labels()
    else: generate(tag)
