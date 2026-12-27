"""Look at both aircraft from many sides, find where they differ, repaint those places, keep only what looks better.

Every ray of a view meets the War Thunder model and the DCS model. Where both are hit at nearly the same place, the two colours must agree within
a small shift (the models differ by some millimetres). Where they do not, the texel gets a vote for War Thunder's colour, and one for its own colour
wherever it is right: a texel that DCS uses in several places ends up with what is right for most of the surface in sight. A repainted patch stays only if
all views together look better with it; what is left over is reported with its place."""
import numpy as np, torch, warp as wp

wp.config.quiet = True
wp.init()


@wp.kernel
def _cast(m: wp.uint64, o: wp.vec3, r: wp.vec3, u: wp.vec3, d: wp.vec3, w: int, first: int, step: float, f: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = first + i
    q = wp.mesh_query_ray(m, o + r * (wp.float32(n % w) + 0.5) * step + u * (wp.float32(n // w) + 0.5) * step, d, 1000.0)
    f[i] = -1
    if q.result:
        f[i] = q.face
        b[i] = wp.vec3(q.u, q.v, q.t)


@wp.kernel
def _look(m: wp.uint64, p: wp.array(dtype=wp.vec3), d: wp.vec3, f: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(m, p[i] - d * 0.04, d, 0.08)  # the outermost face on the way to the point, not more than 4 cm from it
    f[i] = -1
    if q.result:
        f[i] = q.face
        b[i] = wp.vec3(q.u, q.v, 0.0)


class Model:
    """Triangles with textures. tex: number of the texture per triangle, -1 for none; pics: uint8 pictures; uv: v from below."""
    def __init__(self, p, uv, tex, pics, both=None, dev="cuda:0", layer=None):
        """layer: a second sheet of paint over the first (DCS's decals): (number of its picture, opacity H x W, its uv per triangle, which triangles have it)."""
        self.dev, self.pics = dev, pics
        self.p = torch.as_tensor(p.astype(np.float32), device=dev)
        self.uv = torch.as_tensor(np.nan_to_num(uv).astype(np.float32), device=dev)
        self.tex = torch.as_tensor(tex.astype(np.int64), device=dev)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.n = torch.as_tensor((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32), device=dev)
        self.size = torch.as_tensor(np.array([q.shape[:2] for q in pics] + [(1, 1)]), device=dev)
        self.base = torch.as_tensor(np.cumsum([0] + [q.shape[0] * q.shape[1] for q in pics]), device=dev)
        self.cells = torch.as_tensor(np.cumsum([0] + [(q.shape[0] // 2) * (q.shape[1] // 2) for q in pics]), device=dev)  # votes are counted per 2 x 2 texels
        self.both = torch.zeros(len(p), dtype=torch.bool, device=dev) if both is None else torch.as_tensor(both, device=dev)
        self.layer, self.sheet = -1, {}
        if layer is not None:
            self.layer, a, uv2, on = layer
            on = on & np.isfinite(uv2).all((1, 2)) & (np.nan_to_num(uv2, nan=-9) > -.01).all((1, 2)) & (np.nan_to_num(uv2, nan=9) < 1.01).all((1, 2))
            self.alpha, self.on = torch.as_tensor(a.reshape(-1) > 127, device=dev), torch.as_tensor(on, device=dev)
            self.uv2 = torch.as_tensor(np.nan_to_num(uv2).astype(np.float32), device=dev)
        self.load()

    def facing(self, d):
        """The faces that look towards a camera with direction d, as a mesh, and their numbers. Wings are often two one-sided sheets in the very same place."""
        k = torch.nonzero((self.n @ torch.as_tensor(np.asarray(d, np.float32), device=self.dev) < 0) | self.both).view(-1)
        q = self.p[k].reshape(-1, 3).contiguous()
        return wp.Mesh(wp.from_torch(q, dtype=wp.vec3), wp.from_torch(torch.arange(len(q), dtype=torch.int32, device=self.dev))), k

    def coords(self, i, f):
        """Texture coordinates of the faces f in picture i."""
        return self.uv2[f] if i == self.layer else self.uv[f]

    def pieces(self, i):
        """Per face the number of the sheet it belongs to: faces that hang together in space and in picture i, not mirrored. A texel used twice (left and right half, two equal fairings) lies on two sheets."""
        k = i == self.layer
        if k not in self.sheet:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            p, uv, n = self.p.cpu().numpy(), (self.uv2 if k else self.uv).cpu().numpy(), len(self.p)
            a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            turn = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0) * 2 + self.tex.cpu().numpy() * 4
            q = np.concatenate([np.round(p * 5e3), np.round(uv * 16384), np.broadcast_to(turn[:, None, None], (n, 3, 1))], 2).astype(np.int64).reshape(-1, 6)
            h = (q * np.array([73856093, 19349663, 83492791, 2654435761, 40503, 6700417], np.int64) * 11400714819323).sum(1)
            _, v = np.unique(h, return_inverse=True)
            c = connected_components(coo_matrix((np.ones(3 * n, bool), (np.repeat(np.arange(n), 3), n + v)), shape=(n + v.max() + 1,) * 2), directed=False)[1][:n]
            self.sheet[k] = torch.as_tensor(c.astype(np.int64), device=self.dev)
        return self.sheet[k]

    def load(self):
        self.pix = torch.cat([torch.as_tensor(q.reshape(-1, 3), device=self.dev) for q in self.pics])

    def paint(self, P, D):
        """The colour seen at the points P when looking along D, between texels; second: whether there is any."""
        n = len(P)
        f, b = torch.full((n,), -1, device=self.dev), torch.zeros((n, 3), device=self.dev)
        for d in torch.unique(D, dim=0):
            at = torch.nonzero((D == d).all(1)).view(-1)
            m, num = self.facing(d.cpu().numpy())
            g, c = wp.zeros(len(at), dtype=wp.int32, device=self.dev), wp.zeros(len(at), dtype=wp.vec3, device=self.dev)
            wp.launch(_look, len(at), [m.id, wp.from_torch(P[at].contiguous(), dtype=wp.vec3), wp.vec3(*map(float, d.cpu()))], [g, c], device=self.dev)
            g = wp.to_torch(g).long()
            f[at], b[at] = torch.where(g >= 0, num[g.clamp(min=0)], -1), wp.to_torch(c)
        g = f.clamp(min=0)
        q, t = self.uv[g], self.tex[g].clamp(min=0)
        any_ = (f >= 0) & (self.tex[g] >= 0)
        uv = q[:, 0] * b[:, :1] + q[:, 1] * b[:, 1:2] + q[:, 2] * (1 - b[:, :1] - b[:, 1:2])
        s = self.size[t]
        x, y = (uv[:, 0] % 1) * s[:, 1] - .5, (1 - uv[:, 1] % 1) * s[:, 0] - .5
        X, Y, c = torch.floor(x), torch.floor(y), 0
        for dy in (0, 1):
            for dx in (0, 1):
                w = (x - X if dx else 1 - x + X) * (y - Y if dy else 1 - y + Y)
                c = c + self.pix[self.base[t] + (Y.long() + dy) % s[:, 0] * s[:, 1] + (X.long() + dx) % s[:, 1]].float() * w[:, None]
        return (c + .5).clamp(0, 255).byte(), any_

    def view(self, o, r, u, d, w, h, step):
        """Per ray: face (-1: none), texel (-1: no texture), its cell, depth."""
        F, T, C, Z = [], [], [], []
        mesh, num = self.facing(d)
        for a in range(0, w * h, 1 << 23):
            n = min(1 << 23, w * h - a)
            f, b = wp.zeros(n, dtype=wp.int32, device=self.dev), wp.zeros(n, dtype=wp.vec3, device=self.dev)
            wp.launch(_cast, n, [mesh.id, wp.vec3(*o), wp.vec3(*r), wp.vec3(*u), wp.vec3(*d), w, a, step], [f, b], device=self.dev)
            f, b = wp.to_torch(f).long(), wp.to_torch(b)
            f = torch.where(f >= 0, num[f.clamp(min=0)], -1)
            g = f.clamp(min=0)
            q = self.uv[g]
            uv = q[:, 0] * b[:, :1] + q[:, 1] * b[:, 1:2] + q[:, 2] * (1 - b[:, :1] - b[:, 1:2])
            t = self.tex[g]
            s = self.size[t]
            x, y = ((uv[:, 0] % 1) * s[:, 1]).long().clamp(max=1 << 20), ((1 - uv[:, 1] % 1) * s[:, 0]).long()
            x, y = torch.minimum(x, s[:, 1] - 1), torch.minimum(y, s[:, 0] - 1)
            k = torch.where((f >= 0) & (t >= 0), self.base[t] + y * s[:, 1] + x, -1)
            c = torch.where(k >= 0, self.cells[t] + torch.minimum(y // 2, s[:, 0] // 2 - 1) * (s[:, 1] // 2) + torch.minimum(x // 2, s[:, 1] // 2 - 1), -1)
            if self.layer >= 0:
                q = self.uv2[g]
                uv = q[:, 0] * b[:, :1] + q[:, 1] * b[:, 1:2] + q[:, 2] * (1 - b[:, :1] - b[:, 1:2])
                H, W = self.pics[self.layer].shape[:2]
                x, y = (uv[:, 0].clamp(0, 1) * W).long().clamp(max=W - 1), ((1 - uv[:, 1].clamp(0, 1)) * H).long().clamp(max=H - 1)
                top = (f >= 0) & self.on[g]
                top &= self.alpha[y * W + x]
                k = torch.where(top, self.base[self.layer] + y * W + x, k)
                c = torch.where(top, self.cells[self.layer] + (y // 2).clamp(max=H // 2 - 1) * (W // 2) + (x // 2).clamp(max=W // 2 - 1), c)
            F.append(f.int()), T.append(k.int()), C.append(c.int()), Z.append(b[:, 2].clone())
        return tuple(torch.cat(q).view(h, w) for q in (F, T, C, Z))


def directions(n=1):
    """Looking directions: the six main ones, then the twelve and eight between them."""
    out = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                k = abs(x) + abs(y) + abs(z)
                if 1 <= k <= n:
                    out.append((k, (x, y, z)))
    return [np.array(d, float) / np.linalg.norm(d) for _, d in sorted(out, key=lambda q: q[0])]


def cameras(p, step, n):
    lo, hi = p.reshape(-1, 3).min(0), p.reshape(-1, 3).max(0)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for d in directions(n):
        r = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))
        r /= np.linalg.norm(r)
        u = np.cross(r, d)
        a, b, e = c @ r, c @ u, c @ d
        yield d, r * a.min() + u * b.min() + d * (e.min() - 1), r, u, int(np.ptp(a) / step) + 1, int(np.ptp(b) / step) + 1


def _nearest(a, b, valid, r, where):
    """Largest channel difference between a and the best match in b within r pixels; only looked for at `where`, 0 elsewhere."""
    H, W = valid.shape
    out = torch.zeros((H, W), device=a.device)
    at = torch.nonzero(where.view(-1)).view(-1)
    y, x = at // W, at % W
    mine, best = a.view(-1, 3)[at], torch.full((len(at),), 9., device=a.device)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + 1:
                k = (y + dy).clamp(0, H - 1) * W + (x + dx).clamp(0, W - 1)
                best = torch.minimum(best, torch.where(valid.view(-1)[k], (mine - b.view(-1, 3)[k]).abs().amax(-1).float(), 9.))
    out.view(-1)[at] = best
    return out


def _shrink(m, r):
    return -torch.nn.functional.max_pool2d(-m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > .5


def _grow(m, r):
    return torch.nn.functional.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > .5


def compare(wt, dcs, step=.005, views=1, guard=None, near=.035, slack=.015, limit=.16, small=.018, margin=.012):
    """One pass over all views. Yields per view: direction, texel of DCS, colour of War Thunder, weight, wrong, comparable, place maker."""
    P = np.concatenate([wp_np(dcs)])
    rs, rm = max(1, round(slack / step)), max(1, round(small / step / 2))
    for d, o, r, u, w, h in cameras(P, step, views):
        fa, ta, _, za = wt.view(o, r, u, d, w, h, step)
        fb, tb, cb_, zb = dcs.view(o, r, u, d, w, h, step)
        ok = (ta >= 0) & (tb >= 0) & ((za - zb).abs() < near) & ((wt.n[fa.clamp(min=0).long()] * dcs.n[fb.clamp(min=0).long()]).sum(-1).abs() > .5)
        ca = wt.pix[ta.clamp(min=0).long()].half() / 255
        cb = dcs.pix[tb.clamp(min=0).long()].half() / 255
        far = _nearest(cb, ca, ta >= 0, rs, ok & ((cb - ca).abs().amax(-1) > limit * .6))
        gap = _shrink(_grow(ok & (ca.amax(-1) < .2) & (cb.amax(-1) > .3), 1), max(2, round(.032 / step)))
        gap = ok & (ca.amax(-1) < .2) & (cb.amax(-1) > .3) & ~_grow(gap, max(2, round(.032 / step)) + 2)  # narrow black in War Thunder only: the gap of a flap, not paint
        ok &= ~gap
        faint = ok & (far > limit * .6)  # a patch may run on over these, but not begin there
        if guard is not None:
            ok &= ~guard[cb_.clamp(min=0).long()]
            faint &= ok
        ok = _shrink(ok, max(1, round(margin / step)))  # beside an edge the two pictures show different things: rims, shadows of pylons, gaps
        bad = ok & (far > limit)  # DCS shows what War Thunder has nowhere near
        bad = _grow(_shrink(bad, rm), rm) & ok & ((cb - ca).abs().amax(-1) > limit)
        cos = (dcs.n[fb.clamp(min=0).long()] @ torch.as_tensor(d.astype(np.float32), device=dcs.dev)).abs()
        yield d, tb, cb_, ca, cb, cos, bad, ok, (o, r, u, zb, fb, faint)


def wp_np(m):
    return m.p.cpu().numpy()


def _worth(d):
    """How much a look from this side counts where one texel serves two places and only one can be right: people look at an aircraft from above and from the side."""
    return .4 if d[2] > .5 else 1.


def _votes(wt, dcs, step, views, **kw):
    """Per texel: votes against its colour, votes for it, a face that shows it (one where it is wrong, if any), the look with most votes."""
    n, dev = int(dcs.cells[-1]), dcs.dev
    yes, no, best, run = (torch.zeros(n, device=dev) for _ in range(4))
    face, look = torch.full((n,), -1, dtype=torch.int32, device=dev), torch.zeros(n, dtype=torch.int8, device=dev)
    dirs, seen, wrong = [], 0., 0.
    for d, _, t, ca, cb, cos, bad, ok, (o, r, u, z, f, faint) in compare(wt, dcs, step, views, **kw):
        t = t.long()
        w = cos ** 2 * (cos > .5) * _worth(d)
        b, g = bad & (w > 0), ok & ~bad & ~faint & (w > 0)  # what differs but is too narrow to count as wrong speaks neither for nor against
        yes.index_add_(0, t[b], w[b])
        no.index_add_(0, t[g], w[g])
        h = faint & (w > 0)
        run.index_add_(0, t[h], w[h])
        for m, extra in ((g, 0.), (h & ~b, 1.), (b, 2.)):  # where it is wrong counts more
            q = w[m] + extra
            up = q > best[t[m]]
            k = t[m][up]
            best[k], face[k], look[k] = q[up], f[m][up].int(), len(dirs)
        dirs.append(d)
        seen, wrong = seen + float(ok.sum()) * step * step, wrong + float(bad.sum()) * step * step
    return yes, no, run, face, look, dirs, seen, wrong


def _judge(wt, dcs, step, views, patch, count, **kw):
    """Per patch, over all views: area that is wrong, unrest (sum of the steps from pixel to pixel) of DCS, of War Thunder, sum of the colour
    differences, and the unrest across the patch's rim, of DCS and of War Thunder. Then the same six with looks from below counting less (_worth)."""
    out = torch.zeros((12, count + 1), device=dcs.dev)
    for d, _, t, ca, cb, cos, bad, ok, _ in compare(wt, dcs, step, views, **kw):
        k = torch.where(ok, patch[t.clamp(min=0).long()], 0).long()
        w = cos * (cos > .5)
        one = torch.zeros((6, count + 1), device=dcs.dev)
        one[0].index_add_(0, k[bad], w[bad])
        one[3].index_add_(0, k[ok], ((ca - cb).abs().amax(-1).float() * w)[ok])
        for j, c in ((1, cb), (2, ca)):
            for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
                both = ok[a] & ok[b]
                e = (c[a] - c[b]).abs().amax(-1).float() * w[a]
                inside, rim = both & (k[a] > 0) & (k[a] == k[b]), both & (k[a] != k[b])
                one[j].index_add_(0, k[a][inside], e[inside])
                one[j + 3].index_add_(0, torch.maximum(k[a], k[b])[rim], e[rim])
        out[:6] += one
        out[6:] += one * _worth(d)
    out[:, 0] = 0
    return out * step * step


def _repaint(wt, dcs, yes, no, run, face, look, dirs, guard=None, close=.008, rim=.015):
    """Whole patches: the wrong cells, what lies between them and a rim, all seen from the one side that has most to say. Returns texels, colours; the patch of
    each cell, their number."""
    import cv2
    out, dev, num = [], dcs.dev, 0
    win, patch = (yes > no) & (face >= 0), torch.zeros(len(yes), dtype=torch.int32, device=dcs.dev)
    for i, q in enumerate(dcs.pics):
        H, W = q.shape[0] // 2, q.shape[1] // 2
        a, b = int(dcs.cells[i]), int(dcs.cells[i + 1])
        m = win[a:b].view(H, W)
        own = None if guard is None or guard[i] is None else torch.as_tensor(guard[i], device=dev)
        if own is not None:
            m = m & ~own
        if not bool(m.any()):
            continue
        more = m | (run[a:b] > no[a:b]).view(H, W) & (face[a:b] >= 0).view(H, W)
        if own is not None:
            more &= ~own
        _, L = cv2.connectedComponents(_grow(more, 1).cpu().numpy().astype(np.uint8), connectivity=8)
        L = torch.as_tensor(L, device=dev)
        has = torch.zeros(int(L.max()) + 1, dtype=torch.bool, device=dev)
        has[L[m].long()] = True
        has[0] = False
        seed, m = m, more & has[L.long()]
        f = face[a:b][m.view(-1)].long()  # metres per cell here
        uv = dcs.coords(i, f)
        e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        A3 = torch.linalg.cross(dcs.p[f, 1] - dcs.p[f, 0], dcs.p[f, 2] - dcs.p[f, 0]).norm(dim=1)
        mm = float(torch.sqrt(A3 / ((e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).abs() * H * W).clamp(min=1e-9)).median().clamp(5e-4, .03))
        c, g = max(1, min(16, round(close / mm))), max(1, min(24, round(rim / mm)))
        full = _grow(_shrink(_grow(m, c), c) | m, g)
        _, L = cv2.connectedComponents(full.cpu().numpy().astype(np.uint8), connectivity=8)  # one patch, one sheet: the one with most votes; other sheets only where that one does not reach
        L, sheet = torch.as_tensor(L, device=dev).long(), torch.where(face[a:b] >= 0, dcs.pieces(i)[face[a:b].clamp(min=0).long()], -2).view(H, W)
        w = torch.nonzero((seed & (L > 0)).view(-1)).view(-1)
        ns = int(sheet.max()) + 1
        u, at = torch.unique(L.view(-1)[w] * ns + sheet.view(-1)[w], return_inverse=True)
        s = torch.zeros(len(u), device=dev).index_add_(0, at, yes[a:b][w])
        u, top = u[torch.argsort(s)].cpu().numpy(), np.full(int(L.max()) + 1, -3)
        top[u // ns] = u % ns  # the last one counts
        main = sheet == torch.as_tensor(top, device=dev)[L]
        num_ = torch.arange(a, b, device=dev, dtype=torch.int32).view(H, W)
        lab = torch.where(main, num_, -1)  # the nearest cell whose face is known
        for rest in (False, True):
            if rest:
                lab = torch.where((lab < 0) & (sheet >= 0), num_, lab)
            for _ in range(max(2, round(.006 / mm))):
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    lab = torch.where((lab < 0) & full, torch.roll(lab, (dy, dx), (0, 1)), lab)
        full &= lab >= 0
        if own is not None:
            full &= ~own
        cnt, L = cv2.connectedComponents(full.cpu().numpy().astype(np.uint8), connectivity=8)
        L = torch.as_tensor(L, device=dev).view(-1)
        patch[a:b] = torch.where(L > 0, L + num, 0)
        tab = torch.zeros((cnt, len(dirs)), device=dev)
        w = torch.nonzero((seed & main).view(-1) & (L > 0)).view(-1)
        tab.view(-1).index_add_(0, L[w].long() * len(dirs) + look[a:b][w].long(), yes[a:b][w])
        side = tab.argmax(1)
        num += cnt
        cell = torch.nonzero(full.view(-1)).view(-1)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):  # the four texels of each cell
            y, x = cell // W * 2 + dy, cell % W * 2 + dx
            D = torch.as_tensor(np.array(dirs, np.float32), device=dev)[side[L[cell].long()]]
            f = face[lab.view(-1)[cell].long()].long()
            uv = dcs.coords(i, f)
            p = torch.stack([(x + .5) / q.shape[1], 1 - (y + .5) / q.shape[0]], 1)
            p = p + torch.round(uv.mean(1) - p)
            e1, e2, h = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0], p - uv[:, 0]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            good = (det.abs() > 1e-12) & ((dcs.n[f] * D).sum(1).abs() > .3)
            det = torch.where(det.abs() > 1e-12, det, 1.)
            s, t = (h[:, 0] * e2[:, 1] - h[:, 1] * e2[:, 0]) / det, (e1[:, 0] * h[:, 1] - e1[:, 1] * h[:, 0]) / det
            P = dcs.p[f]
            P = P[:, 0] + (P[:, 1] - P[:, 0]) * s[:, None] + (P[:, 2] - P[:, 0]) * t[:, None]
            col, hit = wt.paint(P, D)
            good &= hit
            out.append((int(dcs.base[i]) + y[good] * q.shape[1] + x[good], col[good], a + cell[good]))
    return out, patch, num


def own_detail(pic, stock):
    """Cells (2 x 2 texels) of a finished picture that still show DCS's own paint: the same colour, or the same pattern of a vent, grille or panel. For repair(guard=)."""
    import cv2
    h, w = pic.shape[:2]
    stock = cv2.resize(np.asarray(stock)[..., :3], (w, h), interpolation=cv2.INTER_LINEAR) if stock.shape[:2] != (h, w) else np.asarray(stock)[..., :3]
    same = np.abs(stock.astype(np.int16) - pic).max(-1) < 6
    a, b = (cv2.resize(cv2.cvtColor(np.ascontiguousarray(q), cv2.COLOR_RGB2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32) for q in (pic, stock))
    m = lambda q: cv2.blur(q, (13, 13))
    va, vb = m(a * a) - m(a) ** 2, m(b * b) - m(b) ** 2
    like = (m(a * b) - m(a) * m(b)) / np.sqrt(np.maximum(va * vb, 1)) > .8
    like &= (va > 120) & (vb > 120)  # strong pattern in both
    like = cv2.erode(like.astype(np.uint8), np.ones((11, 11)))  # the window makes a band 13 cells wide of every single panel line: only grilles and vents are wider
    like = cv2.dilate(cv2.morphologyEx(like, cv2.MORPH_OPEN, np.ones((3, 3))), np.ones((9, 9)))
    same = same[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).sum((1, 3)) >= 3
    same = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    return cv2.dilate(cv2.dilate(like, np.ones((13, 13))) | cv2.dilate(same, np.ones((5, 5))), np.ones((3, 3))) > 0


CLOSE = dict(margin=.004, limit=.3, small=.012)  # compare() for the last look: only strong differences, but right up to every gap and edge


def propose(wt, dcs, step=.004, views=2, better=.5, least=3e-3, guard=None, log=print, every=False, **kw):
    """What would look more like War Thunder. dcs.pics stay as they are.
    guard: per picture a mask of cells to leave alone (own_detail), or None. least: m2 of difference a place must have.
    Returns a list of dicts: texels (numbers over all pictures), colours, area before and after, sure (nothing speaks against it), view (direction), place."""
    if guard is not None:
        flat = [torch.zeros((q.shape[0] // 2) * (q.shape[1] // 2), dtype=torch.bool) if g is None else torch.as_tensor(g).reshape(-1) for q, g in zip(dcs.pics, guard)]
        kw["guard"] = torch.cat(flat).to(dcs.dev)
    yes, no, run, face, look, dirs, seen, wrong = _votes(wt, dcs, step, views, **kw)
    log(f"{wrong:.3f} m2 of {seen:.0f} m2 in sight differ")
    new, patch, num = _repaint(wt, dcs, yes, no, run, face, look, dirs, guard)
    if not new:
        return []
    old = [dcs.pix[at].clone() for at, _, _ in new]
    before = _judge(wt, dcs, step, views, patch, num, **kw)
    for at, col, _ in new:
        dcs.pix[at] = col
    after = _judge(wt, dcs, step, views, patch, num, **kw)
    for (at, _, _), was in zip(new, old):
        dcs.pix[at] = was
    def fine(b, a):
        g = (a[0] < b[0] * better) & (a[3] < b[3] * .7) & ((a[1] <= torch.maximum(b[1], b[2] * 1.15) + 1e-5) | ("limit" in kw) & (a[0] < b[0] * .03))  # after the last look nothing is wrong any more: then the picture may have more in it than before
        return g, g & (a[4] <= torch.maximum(b[4], b[5]) * 1.1 + 1e-5)  # sure: it does not end in the middle of a thing

    (good, sure), (good2, sure2) = fine(before[:6], after[:6]), fine(before[6:], after[6:])
    pick = (~good & good2).long() * 6  # better only because the upper side counts more: judged by those numbers
    big = before[0] > least
    good, sure = (good | good2) & big, torch.where(pick > 0, sure2, sure) & big
    at, col, k = (torch.cat([q[j] for q in new]) for j in range(3))
    cell, k = k, patch[k].long()
    out = []
    for n in torch.nonzero(big if every else good).view(-1).tolist():
        m = k == n
        if not bool(m.any()):  # War Thunder has no paint there to take
            continue
        f, d = face[cell[m]], look[cell[m]]
        f, d = f[f >= 0].long(), d[f >= 0].long()
        side = int(torch.bincount(d).argmax()) if len(d) else 0
        c = dcs.p[f[d == side]].mean(1) if len(d) else dcs.p[:1].mean(1)
        mid = c.median(0).values
        out.append(dict(texels=at[m].cpu().numpy(), colours=col[m].cpu().numpy(), before=float(before[pick[n], n]), after=float(after[pick[n], n]), sure=bool(sure[n]), good=bool(good[n]), nums=torch.stack([before[:, n], after[:, n]]).cpu().tolist(), view=dirs[side].tolist(),
                        place=mid.cpu().tolist(), size=float((c - mid).norm(dim=1).quantile(.95)) if len(c) else .1))
    return sorted(out, key=lambda q: -q["before"])


def apply(dcs, chosen):
    """Paints the chosen proposals into dcs.pics."""
    for q in chosen:
        dcs.pix[torch.as_tensor(q["texels"], device=dcs.dev)] = torch.as_tensor(q["colours"], device=dcs.dev)
    for i, q in enumerate(dcs.pics):
        dcs.pics[i] = dcs.pix[int(dcs.base[i]):int(dcs.base[i + 1])].view(q.shape).cpu().numpy()


def picture(wt, dcs, q, n=200):
    """War Thunder | now | proposed, n pixels each, around a proposal."""
    d = np.array(q["view"])
    r = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))
    r /= np.linalg.norm(r)
    u, w = np.cross(r, d), float(np.clip(q["size"] * 3, .35, 2.))
    o = np.array(q["place"]) - d * 30 - (r + u) * w / 2
    at = torch.as_tensor(q["texels"], device=dcs.dev)
    was, out = dcs.pix[at].clone(), []
    for m, change in ((wt, False), (dcs, False), (dcs, True)):
        if change:
            dcs.pix[at] = torch.as_tensor(q["colours"], device=dcs.dev)
        f, t, _, _ = m.view(o, r, u, d, n, n, w / n)
        none = torch.where((f >= 0)[..., None], torch.tensor([90, 51, 113], device=dcs.dev), torch.tensor([128, 128, 128], device=dcs.dev)).byte()
        out.append(torch.where((t >= 0)[..., None], m.pix[t.clamp(min=0).long()], none).flip(0).cpu().numpy())
    dcs.pix[at] = was
    return np.concatenate(out, 1)


def improve(wt, dcs, stocks, rounds=3, step=.005, log=print, keep=None, close=2):
    """Finds what looks different, repairs it, judges each repair and looks again until nothing gets better. Changes dcs.pics; nobody has to look.
    stocks: DCS's own picture per texture (None where there is none), any size. keep: list that gets (round, proposal, taken, picture).
    close: last looks at strong differences right beside gaps and edges, which the first ones leave out. Returns the number of repairs."""
    import cv2
    from . import judge
    full = []
    for q, s in zip(dcs.pics, stocks):
        s = None if s is None else np.ascontiguousarray(np.asarray(s)[..., :3])
        full.append(s if s is None or s.shape[:2] == q.shape[:2] else cv2.resize(s, q.shape[1::-1], interpolation=cv2.INTER_LINEAR))
    base, done, n = dcs.base.cpu().numpy(), 0, 0
    for near, most in ((False, rounds), (True, close)):
        for _ in range(most):
            n += 1
            guard = [None if s is None else own_detail(q, s) for q, s in zip(dcs.pics, full)]
            found = propose(wt, dcs, .004 if near else step, 2, guard=guard, log=lambda s: log(f"look {n}: {s}"), **(dict(CLOSE, least=1e-3) if near else {}))
            taken = []
            for q in found:
                k = q["texels"]
                i = int(np.bincount(np.searchsorted(base, k, "right") - 1).argmax())
                k = k[(k >= base[i]) & (k < base[i + 1])] - base[i]
                q["own"] = [0.] * 4 if full[i] is None else judge.own(dcs.pics[i].reshape(-1, 3)[k], full[i].reshape(-1, 3)[k])
                pic = picture(wt, dcs, q)
                yes = judge.accept(judge.features(pic, q), near)
                if yes:
                    taken.append(q)
                if keep is not None:
                    keep.append((n - 1, q, yes, pic))
            apply(dcs, taken)
            done += len(taken)
            log(f"look {n}: {len(found)} places, {len(taken)} repaired")
            if not taken:
                break
    return done
