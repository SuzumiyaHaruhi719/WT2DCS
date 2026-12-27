"""DCS .edm -> triangle soup (npz) + material inventory (json). Plain Python: no Blender, no importer add-on.

OUT.npz  p (T,3,3) metres, x forward / y left / z up; uv, uv1, uv2 (T,3,2) UV channels 0-2 with v flipped (row = (1-v)*H),
         NaN where absent; mat, obj (T,) indices into mats, objs; hid (T,) hidden with these args (loadout parts, damage)
OUT_inv.json  {"mats": {name: {"tex": {slot: texture}, "uvch": {slot: uv set}, "visible", "tris", "blending", "culling"}}}
Animation arguments default to 0 (gear up, wings forward, surfaces neutral); --args poses the model.
"""
from .paths import THREADS
import json, re, sys
import numpy as np
from .edmlib import types as t
from .edmlib.parser import EDMFileParser, EDMParseError


class Fast(EDMFileParser):
    """Vertex and index blocks straight into numpy (the stock reader builds Python tuples)."""
    want = 0

    def _read_named_list_with_recovery(self, out, category):
        """No silent resync: a part that cannot be read must stop the dump, not leave a hole in the aircraft."""
        n = self.r.uint()
        if category == "RENDER_NODES": self.want = n
        for _ in range(n): out.append(self._read_named_type())

    def _read_vertex_data(self):
        n, s = self.r.uint(), self.r.uint()
        return np.frombuffer(self.r.read_raw(4*n*s), "<f4").reshape(n, s) if n*s else np.zeros((0, 0), np.float32)

    def _read_index_data(self):
        k, n, _ = self.r.uchar(), self.r.uint(), self.r.uint()
        dt = {0: "u1", 1: "<u2", 2: "<u4"}[k]
        return np.frombuffer(self.r.read_raw(n*np.dtype(dt).itemsize), dt).astype(np.int64)

    def _number_node(self):
        """A render node whose slot-3 number texture is shifted by arguments. The stock reader does not know its body, skips it and
        may lose every part behind it. Tail: count, then per control (argument u, step u, argument v, step v); the same again for every
        further parent of a merged mesh (the Mi-8's two wheels)."""
        n = self._render_node()
        for _ in range(max(len(n.parents or []), 1)):
            k = self.r.uint()
            if k > 64: raise EDMParseError(f"number node with {k} controls")
            self.r.read_raw(16*k)
        return n

    def _arg_visibility_node(self):
        """The MiG-19P's exporter puts a unit matrix (16 floats) behind some of these: 1.0 is no node type."""
        n = super()._arg_visibility_node(); a = self.r.tell(); self.r.f.seek(a); z = self.r.f.read(64); one = np.eye(4, dtype="<f4").tobytes(); self.r.f.seek(a+64 if z == one else a); return n

    spot = 0

    def _fake_spot_lights(self):
        """Newer models (MiG-29A Fulcrum) store a direction (3 floats) behind each spot light."""
        a = self.r.tell(); n = super()._fake_spot_lights(); b = self.r.tell(); T = self.r.string_table or []
        self.r.f.seek(b); z = self.r.f.read(4096); cnt = max((b-a)//65, 1)
        good = [k for k in [self.spot*j for j in (1,) if self.spot]+[0]+[12*j for j in range(1, cnt+1)] if k+4 <= len(z) and (lambda i: i < len(T) and T[i].startswith("model::"))(int.from_bytes(z[k:k+4], "little"))]
        self.r.f.seek(b+(good[0] if good else 0)); return n


def quat(q):
    w, x, y, z = np.asarray(q, float)/(np.linalg.norm(q)+1e-300)
    m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    return m


def key_at(keys, v, slerp=False):
    f = [k.frame for k in keys]
    if v <= f[0]: return np.array(keys[0].value, float)
    if v >= f[-1]: return np.array(keys[-1].value, float)
    i = int(np.searchsorted(f, v, "right"))-1; u = (v-f[i])/(f[i+1]-f[i]+1e-300)
    a, b = np.array(keys[i].value, float), np.array(keys[i+1].value, float)
    if not slerp: return a+(b-a)*u
    if a @ b < 0: b = -b
    th = np.arccos(np.clip(a @ b, -1, 1))
    return a+(b-a)*u if th < 1e-6 else (np.sin((1-u)*th)*a+np.sin(u*th)*b)/np.sin(th)


def tr(v): m = np.eye(4); m[:3, 3] = v; return m
def mat(m): return np.array(m, float).reshape(4, 4).T if len(m) == 16 else np.eye(4)


class Scene:
    def __init__(self, edm, args):
        self.e, self.args = edm, args; self.cache = {}
        kids = {}
        for i, n in enumerate(edm.nodes): kids.setdefault(n.parent_idx, []).append(i)
        self.level = {c: k for i, n in enumerate(edm.nodes) if isinstance(n, t.LodNode) for k, c in enumerate(kids.get(i, []))}

    def local(self, n):
        if isinstance(n, t.TransformNode): return mat(n.matrix)
        if isinstance(n, t.BoneNode): return mat(n.matrix1)
        if isinstance(n, t.ArgAnimationNode):  # OSG order, checked on six known dumps: M T(position + keys) q1 R(keys) [q2 S q2^-1]
            b = n.base; pos = np.array(b.position, float); R = np.eye(4); S = np.ones(3)
            for a, ks in n.pos_data:
                if ks: pos = pos+key_at(ks, self.args.get(a, 0.0))
            for a, ks in n.rot_data:
                if ks: R = R @ quat(key_at(ks, self.args.get(a, 0.0), True))
            for a, (_, ks) in n.scale_data:
                if ks: S = S*key_at(ks, self.args.get(a, 0.0))
            q2 = quat(b.quat2)
            return mat(b.matrix) @ tr(pos) @ quat(b.quat1) @ R @ q2 @ np.diag([*(np.array(b.scale)*S), 1.0]) @ q2.T
        return np.eye(4)

    def world(self, i):
        """(world matrix, shown with these args, LOD level) of node i."""
        if i < 0 or i >= len(self.e.nodes): return np.eye(4), True, 0, False
        if i in self.cache: return self.cache[i]
        n = self.e.nodes[i]; M, ok, lv, ct = self.world(n.parent_idx) if n.parent_idx != i else (np.eye(4), True, 0, False)
        if isinstance(n, t.ArgVisibilityNode): ok = ok and all(any(lo <= self.args.get(a, 0.0) < hi for lo, hi in rs) for a, rs in n.vis_data)
        if isinstance(n, t.ArgAnimationNode): ct = ct or any(a in CTL and len(ks) > 1 for a, ks in list(n.rot_data)+list(n.pos_data))
        r = (M @ self.local(n), ok, max(lv, self.level.get(i, 0)), ct); self.cache[i] = r
        return r


CTL = set(range(9, 19)) | {21}  # DCS arguments: 9/10 flaps, 11/12 ailerons, 13/14 slats, 15/16 elevators, 17/18 rudders, 21 airbrake
AX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # EDM x fwd, y up, z right -> x fwd, y left, z up


def soup(path, args=None):
    sys.setrecursionlimit(100000)
    with open(path, "rb") as f: r = Fast(f); e = r.parse(); e.want = r.want
    if len(e.render_nodes) < e.want: raise EDMParseError(f"{path}: only {len(e.render_nodes)} of {e.want} render nodes read")
    sc = Scene(e, {int(k): float(v) for k, v in (args or {}).items()}); mats = e.root.materials
    P, U, M, O, H, Q, objs, inv, note = [], [[], [], []], [], [], [], [], [], {}, {"lod_skipped": 0, "damage_named": 0, "nodes": len(e.render_nodes), "nodes_in_file": e.want}
    for n in e.render_nodes:
        if not isinstance(n, (t.RenderNode, t.SkinNode)) or not len(n.index_data) or not len(n.vertex_data): continue
        mt = mats[n.material_id]; fm = mt.vertex_format; V = np.asarray(n.vertex_data, np.float64); I = n.index_data[:len(n.index_data)//3*3]
        off = lambda c: fm.offset_of(c)
        x = np.c_[V[:, off(0):off(0)+3], np.ones(len(V))]; parts = []
        if isinstance(n, t.SkinNode):
            B = [sc.world(b) for b in n.bones]; o = off(21)
            inv_b = [mat(getattr(e.nodes[b], "matrix2", ()) or getattr(e.nodes[b], "bone_transform", None) or ()) for b in n.bones]
            A = np.stack([w[0] @ ib for w, ib in zip(B, inv_b)]) if B else np.eye(4)[None]; nw = min(fm.size_of(21), 4) if o >= 0 else 0; bw = np.zeros((len(V), 4)); bw[:, :nw] = V[:, o:o+nw] if nw else 0
            bi = np.minimum(np.ascontiguousarray(n.vertex_data[:, 3]).astype("<f4").view("u1").reshape(-1, 4).astype(int), len(A)-1); z = bw.sum(1) < 1e-6; bw[z, 0] = 1
            X = np.einsum("vk,vkij,vj->vi", bw/bw.sum(1, keepdims=True), A[bi], x)[:, :3]
            parts.append((X, I, all(b[1] for b in B[:1]), min([b[2] for b in B] or [0]), "", any(b[3] for b in B)))
        else:
            pe = n.parents or [t.ParentEntry(node=-1)]; Ws = [sc.world(q.node) for q in pe]
            if len(pe) == 1: parts.append(((x @ Ws[0][0].T)[:, :3], I, *Ws[0][1:3], "", Ws[0][3]))
            else:
                w = np.nan_to_num(V[:, off(0)+3]) if fm.size_of(0) > 3 else np.zeros(len(V)); k_ = np.clip(np.rint(w), 0, len(pe)-1).astype(int); X = np.einsum("vij,vj->vi", np.stack([q[0] for q in Ws])[k_], x)[:, :3]; tk = k_[I.reshape(-1, 3)[:, 0]]
                parts += [(X, I.reshape(-1, 3)[tk == k].ravel(), *Ws[k][1:3], f"#{k}", Ws[k][3]) for k in np.unique(tk)]
        nm = mt.name.split(".")[0]; q = inv.setdefault(nm, dict(tex={}, uvch={}, visible=False, tris=0, blending=mt.blending, culling=mt.culling, shader=mt.material_name))
        for x_ in mt.textures:
            q["tex"][str(x_.index)] = x_.name; tc = mt.texture_coordinates_channels
            if x_.index < len(tc): q["uvch"][str(x_.index)] = int(tc[x_.index]) if tc[x_.index] < 1 << 31 else -1
        for X, idx, ok, lv, sfx, ct in parts:
            if lv > 0: note["lod_skipped"] += len(idx)//3; continue
            if not ok and re.search(r"_dam(\b|_|\.|\d)|damage", n.name, re.I): note["damage_named"] += len(idx)//3; continue
            f = idx.reshape(-1, 3)
            if not len(f): continue
            P.append((X @ AX.T)[f]); q["tris"] += len(f); q["visible"] |= ok
            for k in range(3):
                o = off(4+k); U[k].append(np.stack([V[f, o], 1-V[f, o+1]], -1) if o >= 0 and fm.size_of(4+k) >= 2 else np.full((len(f), 3, 2), np.nan))
            M += [nm]*len(f); O.append(np.full(len(f), len(objs))); H.append(np.full(len(f), not ok)); Q.append(np.full(len(f), ct)); objs.append(n.name+sfx)
    names = list(dict.fromkeys(M)); ix = {m: i for i, m in enumerate(names)}
    return dict(p=np.concatenate(P), uv=np.concatenate(U[0]), uv1=np.concatenate(U[1]), uv2=np.concatenate(U[2]), mat=np.array([ix[m] for m in M]), obj=np.concatenate(O),
                hid=np.concatenate(H), ctl=np.concatenate(Q), mats=np.array(names), objs=np.array(objs)), inv, note


class Rays:
    """Embree scene over a triangle soup."""
    def __init__(self, tris):
        from embreex import rtcore_scene as rs
        from embreex.mesh_construction import TriangleMesh
        self.s = rs.EmbreeScene(); TriangleMesh(self.s, tris.astype(np.float32))

    def hit(self, o, d, far=1e9):
        r = self.s.run(o.astype(np.float32), d.astype(np.float32), dists=np.full(len(o), far, np.float32), query="INTERSECT"); return r


DIRS = np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]+[(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)], float); DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)


VER = 7  # bump when the dump changes: run.py then dumps again
GHOST = re.compile(r"vape|_vfx_|^helper$|_owv|_anti_collision_|_position[lrt]$", re.I)  # drawn only as an effect or never: the F-4E's vapour sheets lay over both wings, hid them from
#   every visibility test and covered them in the check images. Dumps of other aircraft stay valid.
EFFECT = re.compile(r"glass|steklo|blur|disk|flame|forsa|afterburn|wisp|vapor|skeleton|shadow|light|lamp|bano|banno", re.I)


def enclosed(p, glass):
    """Triangles nobody can see: rays in 14 directions from the centroid and from points near the corners all hit the solid,
    shown model (`glass`: hidden parts, glass, effects and rotor discs never hide anything)."""
    R = Rays(p[~glass]); c = p.mean(1); pts = np.stack([c]+[.75*p[:, k]+.25*c for k in range(3)], 1).reshape(-1, 3); op = np.zeros(len(pts), bool)
    for d in DIRS:
        k = np.flatnonzero(~op); op[k] = R.s.run((pts[k]+d*.003).astype(np.float32), np.repeat(d[None], len(k), 0).astype(np.float32)) < 0
    return ~op.reshape(-1, 4).any(1)


def blind(p, uv, mat, shown, solid, res=1024):
    """Shown triangles whose front nobody can see, when a triangle seen from the front paints the same texels. DCS wings and fins are
    pairs of one-sided sheets in one place, one facing out, one facing into the wing; the inner one brought the underside's paint
    onto the top. Sheets seen only from behind (thin doors, blades) keep their texels: nothing else paints them."""
    from .bake import raster
    n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-300; k = np.flatnonzero(shown); R = Rays(p[solid]); c = p[k].mean(1); pts = np.stack([c]+[.75*p[k, i]+.25*c for i in range(3)], 1).reshape(-1, 3); nn = np.repeat(n[k], 4, 0); op = np.zeros(len(pts), bool)
    D = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float); D /= np.linalg.norm(D, axis=1, keepdims=True)
    for d in D:
        j = np.flatnonzero(~op & (nn @ d > .25)); op[j] = R.s.run((pts[j]+nn[j]*.002+d*.001).astype(np.float32), np.repeat(d[None], len(j), 0).astype(np.float32)) < 0
    seen = np.zeros(len(p), bool); seen[k] = op.reshape(-1, 4).any(1); b = np.array([[1/3, 1/3, 1/3], [.7, .15, .15], [.15, .7, .15], [.15, .15, .7], [.45, .45, .1], [.1, .45, .45], [.45, .1, .45]]); out = np.zeros(len(p), bool)
    for m in np.unique(mat[k]):
        t = np.flatnonzero((mat == m) & shown & np.isfinite(uv).all((1, 2))); f, h = t[seen[t]], t[~seen[t]]
        if not len(f) or not len(h): continue
        cov = raster(uv, f, res, res)[0] >= 0; q = np.einsum("ij,tjk->tik", b, uv[h]); out[h] = cov[np.mod((1-q[..., 1])*res, res).astype(int)*res+np.mod(q[..., 0]*res, res).astype(int)].mean(1) >= .8
    return out


def doubles(p, obj, hid, uv, mat, cell=.03, frac=.6, res=512):
    """Hidden objects lying on shown surface whose texels a shown part already covers (damage-cut variants, unlit digits).
    Loadout parts elsewhere stay, and so do doors that are open or stowed at rest: their texels belong to them alone."""
    from scipy.spatial import cKDTree
    if not hid.any() or hid.all(): return np.zeros(len(p), bool)
    rng = np.random.default_rng(0)
    def smp(q):
        a = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)/2; i = np.repeat(np.arange(len(q)), np.minimum(np.ceil(a/cell**2), 20000).astype(int)+1); b = rng.random((len(i), 2)); f = b.sum(1) > 1; b[f] = 1-b[f]
        return q[i, 0]+b[:, :1]*(q[i, 1]-q[i, 0])+b[:, 1:]*(q[i, 2]-q[i, 0])
    T = cKDTree(smp(p[~hid])); out = np.zeros(len(p), bool); cov = np.zeros((mat.max()+1, res*res), bool); b = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
    def px(t):
        q = np.nan_to_num(np.einsum("ij,tjk->tik", b, uv[t])); return (np.mod((1-q[..., 1])*res, res).astype(int)*res+np.mod(q[..., 0]*res, res).astype(int))
    from .bake import raster
    for m in np.unique(mat[~hid]): t = np.flatnonzero((mat == m) & ~hid & np.isfinite(uv).all((1, 2))); cov[m] = raster(uv, t, res, res)[0] >= 0 if len(t) else False
    for o in np.unique(obj[hid]):
        k = obj == o; t = np.flatnonzero(k); a = np.linalg.norm(np.cross(p[t, 1]-p[t, 0], p[t, 2]-p[t, 0]), axis=1)+1e-12
        c = np.average(cov[mat[t][:, None], px(t)].mean(1), weights=a)
        if c >= .9: out |= k; continue  # broken-off fins and wing tips in their damaged pose: the intact part paints the same texels
        if c < .6: continue
        if np.isfinite(T.query(smp(p[k]), distance_upper_bound=cell*1.5, workers=THREADS)[0]).mean() >= frac: out |= k
    return out


def dump(path, out, args=None, keep_internal=False):
    d, inv, note = soup(path, args); n0 = len(d["p"]); gh = np.array([bool(GHOST.search(str(m))) for m in d["mats"]])
    if gh.any():
        for i in np.flatnonzero(gh): q = d["p"][(d["mat"] == i) & ~d["hid"]].reshape(-1, 3); len(q) and print(f"  hidden effect {d['mats'][i]}: {len(q)//3} triangles, {q.min(0).round(1).tolist()} to {q.max(0).round(1).tolist()}")
        d["hid"] = d["hid"] | gh[d["mat"]]
    note["ghost"] = GHOST.pattern
    fx = np.array([bool(EFFECT.search(str(m))) or inv[str(m)]["blending"] not in (0, 2) for m in d["mats"]])[d["mat"]]; gl = fx | d["hid"]
    ext = lambda q: [q.reshape(-1, 3).min(0).round(2).tolist(), q.reshape(-1, 3).max(0).round(2).tolist()] if len(q) else None; note["all"], note["solid_shown"] = ext(d["p"]), ext(d["p"][~gl])
    d["uv"] = d["uv"]-np.floor(np.nan_to_num(d["uv"].mean(1, keepdims=True))+1e-6)
    drop = doubles(d["p"], d["obj"], d["hid"], d["uv"], d["mat"]); n1 = int(drop.sum()); k = np.flatnonzero(~drop)
    e = np.zeros(len(k), bool) if keep_internal else enclosed(d["p"][k], gl[k]); k = k[~e]
    q = blind(d["p"][k], d["uv"][k], d["mat"][k], ~d["hid"][k] & ~fx[k], ~gl[k]); k = k[~q]
    for a in ("p", "uv", "uv1", "uv2", "mat", "obj", "hid", "ctl"): d[a] = d[a][k]
    np.savez_compressed(out, **d); lo, hi = d["p"].reshape(-1, 3).min(0), d["p"].reshape(-1, 3).max(0)
    note["after"] = ext(d["p"][~np.array([bool(EFFECT.search(str(m))) for m in d["mats"]])[d["mat"]] & ~d["hid"]])
    note.update(ver=VER, tris=n0, hidden_doubles=n1, enclosed=int(e.sum()), blind=int(q.sum()), kept=len(k), lo=lo.round(3).tolist(), hi=hi.round(3).tolist())
    json.dump(dict(edm=path, args=args or {}, note=note, mats=inv), open(re.sub(r"\.npz$", "", out)+"_inv.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return note
