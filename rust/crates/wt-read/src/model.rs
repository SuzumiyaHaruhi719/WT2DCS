use super::*;
use glam::{DVec2, DVec3};
use indexmap::IndexMap;
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
};

const MODEL: usize = 0xb4b7d9c4;
const SKEL: usize = 0x56f81b6d;
struct Pack {
    file: Mmap,
    res: BTreeMap<(usize, String), (usize, usize)>,
}
impl Pack {
    fn open(path: &Path) -> Result<Self> {
        let file = map(path)?;
        let b = B(&file);
        check(matches!(b.sub(0, 4)?.0, b"GRP2" | b"GRP3"))?;
        let names = b.sub(b.u(16)?, 4 * b.u(20)?)?;
        let rows = b.sub(b.u(32)?, 12 * b.u(36)?)?;
        let mut ends = vec![b.0.len()];
        let mut res = BTreeMap::new();
        let mut text_size = 0;
        check(rows.0.len() / 12 <= 500000)?;
        for a in rows.0.as_chunks::<12>().0.iter().map(|x| B(x)) {
            let start = a.u(4)?;
            check(start <= file.len())?;
            ends.push(start);
            let cls = a.u(0)?;
            if cls == MODEL || cls == SKEL {
                let name = b.str(names.u(a.h(8)? * 4)?)?;
                text_size += name.len();
                check(name.len() < 1024 && text_size <= 32 << 20)?;
                res.insert((cls, name.into()), (start, 0));
            }
        }
        ends.sort_unstable();
        for (start, end) in res.values_mut() {
            *end = *ends
                .get(ends.partition_point(|x| x <= start))
                .ok_or(Invalid)?
        }
        Ok(Self { file, res })
    }
    fn get(&self, cls: usize, name: &str) -> Option<B<'_>> {
        self.res
            .get(&(cls, name.into()))
            .map(|&(a, b)| B(&self.file[a..b]))
    }
}
pub fn units(game: &Path) -> Result<IndexMap<String, PathBuf>> {
    let root = game.join("content/base/res");
    let mut paths = std::fs::read_dir(root.join("aircrafts"))?
        .map(|x| x.map(|x| x.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("grp")));
    paths.sort();
    let heli = root.join("heliaircrafts.grp");
    if heli.exists() {
        paths.push(heli)
    }
    let mut units = IndexMap::new();
    for path in paths {
        for (cls, name) in Pack::open(&path)?.res.into_keys() {
            if cls == MODEL {
                units.insert(name, path.clone());
            }
        }
    }
    Ok(units)
}
#[derive(Default, Debug, serde::Serialize, PartialEq)]
pub struct Material {
    pub cls: String,
    pub par: String,
    pub tex: BTreeMap<usize, String>,
}
struct Node<'a> {
    name: &'a str,
    params: B<'a>,
    kids: std::ops::Range<usize>,
}
struct Desc<'a> {
    names: Vec<&'a str>,
    data: B<'a>,
    nodes: Vec<Node<'a>>,
}
impl<'a> Desc<'a> {
    fn new(mut b: B<'a>) -> Result<Self> {
        check(b.take(1)?.0 == [1])?;
        let nn = b.var()?;
        let len = b.var()?;
        check(nn < 2000000)?;
        let names = b
            .take(len)?
            .0
            .split(|&x| x == 0)
            .take(nn)
            .map(|s| std::str::from_utf8(s).map_err(|_| Invalid))
            .collect::<Result<Vec<_>>>()?;
        let (n, p, d) = (b.var()?, b.var()?, b.var()?);
        check(n > 0 && n <= 4000000)?;
        let data = b.take(d)?;
        let mut par = b.take(8 * p)?;
        let mut nodes = Vec::with_capacity(n);
        for _ in 0..n {
            let (i, p, k) = (b.var()?, b.var()?, b.var()?);
            let a = if k > 0 { b.var()? } else { 0 };
            check(a + k <= n)?;
            nodes.push(Node {
                name: if i == 0 {
                    ""
                } else {
                    names.get(i - 1).ok_or(Invalid)?
                },
                params: par.take(p * 8)?,
                kids: a..a + k,
            });
        }
        Ok(Self { names, data, nodes })
    }
    fn child(&self, i: usize, s: &str) -> Result<usize> {
        self.nodes[i]
            .kids
            .clone()
            .find(|&j| self.nodes[j].name == s)
            .ok_or_else(|| Error::Message(format!("Missing model section {s}")))
    }
    fn string(&self, v: usize) -> Result<&str> {
        if v >> 31 != 0 {
            self.names.get(v & 0x7fffffff).copied().ok_or(Invalid)
        } else {
            self.data.str(v)
        }
    }
    fn mats(&self, name: &str, section: &str) -> Result<Vec<Material>> {
        let i = self.child(0, name)?;
        let tex = self.nodes[self.child(i, "tex")?].params;
        let mut out = vec![];
        let mut bytes = 0;
        for j in self.nodes[self.child(i, section)?].kids.clone() {
            let mut m = Material::default();
            for pair in self.nodes[j]
                .params
                .0
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| B(x))
            {
                let a = pair.u(0)?;
                let v = pair.u(4)?;
                let k = *self.names.get(a & 0xffffff).ok_or(Invalid)?;
                let dst = match k {
                    "cls" => &mut m.cls,
                    "par" => &mut m.par,
                    _ => {
                        if let Some(slot) = k
                            .strip_prefix('t')
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|_| v < tex.0.len() / 8)
                        {
                            let s = self.string(tex.u(v * 8 + 4)?)?;
                            bytes += s.len();
                            check(bytes < 32 << 20)?;
                            m.tex.insert(slot, s.trim_end_matches('*').into());
                        }
                        continue;
                    }
                };
                let s = self.string(v)?;
                bytes += s.len();
                check(bytes < 32 << 20)?;
                *dst = s.into();
            }
            out.push(m);
        }
        Ok(out)
    }
}
fn desc(game: &Path) -> Result<Vec<u8>> {
    let file = map(&game.join("content/base/res/dynModelDesc.bin"))?;
    let b = B(&file);
    match b.sub(0, 1)?.0[0] {
        1 if b.0.len() <= 64 << 20 => Ok(b.0.into()),
        2 => zstd_bytes(b.sub(4, b.u(0)? >> 8)?.0, 64 << 20),
        _ => Err(Invalid),
    }
}
fn indices(mut b: B, n: usize) -> Result<Vec<u32>> {
    check(matches!(b.take(1)?.0, [0xd0 | 0xd1]) && b.0.len() >= n + 4)?;
    let mut last = [0u32; 2];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let x = b.var()? as u32;
        let sel = (x & 1) as usize;
        let diff = (x >> 2) ^ 0u32.wrapping_sub((x >> 1) & 1);
        last[sel] = last[sel].wrapping_add(diff);
        out.push(last[sel])
    }
    check(b.0.len() == 4)?;
    Ok(out)
}
struct Buffer<'a> {
    v: B<'a>,
    stride: usize,
    idx: Vec<u32>,
    ch: HashMap<(usize, usize), (usize, usize)>,
}
fn buffers(d: B<'_>, hs: usize) -> Result<Vec<Buffer<'_>>> {
    let mut p = d.sub(hs, d.0.len().checked_sub(hs).ok_or(Invalid)?)?;
    let mut out = vec![];
    let mut total = 0;
    check(d.u(20)? <= 65536)?;
    for r in d
        .sub(d.u(16)?, 32 * d.u(20)?)?
        .0
        .as_chunks::<32>()
        .0
        .iter()
        .map(|x| B(x))
    {
        let (cnt, a, b, flags, dec, nd) = (r.u(0)?, r.u(4)?, r.u(8)?, r.u(12)?, r.u(16)?, r.u(20)?);
        let stride = a & 255;
        let packed = (a >> 8) | ((b >> 28) << 24);
        let size = b & 0xfffffff;
        let wide = if flags & 64 != 0 || cnt > 65536 && flags & 32 == 0 {
            4
        } else {
            2
        };
        let mut ch = HashMap::new();
        let mut o = 0;
        check(nd <= 64 && stride > 0)?;
        for z in d
            .sub(dec, 12 * nd)?
            .0
            .as_chunks::<12>()
            .0
            .iter()
            .map(|x| B(x))
        {
            let kind = z.u(0)? >> 16;
            ch.insert((z.u(4)?, z.h(8)?), (kind, o));
            o += [4, 8, 12, 16, 4, 4, 4, 8, 4, 4, 8, 4, 8, 4, 4, 4, 8]
                .get(kind)
                .ok_or(Invalid)?;
        }
        let v = p.take(cnt * stride)?;
        let n = size / wide;
        total += n;
        check(total <= 32000000 && size % wide == 0)?;
        let idx = if flags & 512 != 0 {
            if packed == 0 {
                vec![0; n]
            } else {
                indices(p.take(packed)?, n)?
            }
        } else {
            p.take(size)?
                .0
                .chunks_exact(wide)
                .map(|x| if wide == 4 { B(x).u(0) } else { B(x).h(0) }.map(|i| i as u32))
                .collect::<Result<_>>()?
        };
        out.push(Buffer { v, stride, idx, ch });
    }
    Ok(out)
}

fn skeleton(mut r: B) -> Result<HashMap<String, glam::DMat4>> {
    r.next()?;
    let n = r.next()?;
    let block;
    let r = if n >> 31 != 0 {
        block = r.block()?;
        B(&block)
    } else {
        r
    };
    let mut out = HashMap::new();
    check(n & 0x7fffffff <= 100000)?;
    for a in r
        .sub(0, 160 * (n & 0x7fffffff))?
        .0
        .as_chunks::<160>()
        .0
        .iter()
        .map(|x| B(x))
    {
        let mut m = [0.; 16];
        for (i, v) in m.iter_mut().enumerate() {
            *v = a.f(64 + 4 * i)?
        }
        let name = r.str(a.ptr(152)?)?;
        check(name.len() < 1024)?;
        out.insert(name.into(), glam::DMat4::from_cols_array(&m));
    }
    Ok(out)
}
#[derive(Default)]
pub struct Model {
    pub v: Vec<[f64; 3]>,
    pub vt: Vec<[f64; 2]>,
    pub f: Vec<[u32; 3]>,
    pub fmat: Vec<u16>,
    pub fgrp: Vec<u32>,
    pub mats: Vec<String>,
    pub grps: Vec<String>,
    pub mtl: String,
    pub materials: Vec<Material>,
}
impl Model {
    /// The projection stage consumes the indexed export. Positions are still in WT axes.
    pub fn into_mesh(self) -> soup::Mesh {
        soup::Mesh {
            p: self
                .f
                .iter()
                .map(|f| f.map(|i| DVec3::from_array(self.v[i as usize]).as_vec3()))
                .collect(),
            uv: self
                .f
                .iter()
                .map(|f| f.map(|i| DVec2::from_array(self.vt[i as usize]).as_vec2()))
                .collect(),
            mat: self.fmat,
            part: self.fgrp,
            parts: self.grps,
            mats: self.mats,
            ..Default::default()
        }
    }
    fn finish(&mut self, groups: &[String]) -> Result<()> {
        let mut names = vec![];
        let mut used = HashMap::new();
        for m in &self.materials {
            let stem = if m.tex.is_empty() {
                m.cls.clone()
            } else {
                m.tex
                    .iter()
                    .filter(|(k, _)| !matches!(k, 2 | 3))
                    .map(|(_, v)| {
                        if ["_a", "_c", "_n", "_m", "_t"]
                            .iter()
                            .any(|s| v.ends_with(s))
                        {
                            &v[..v.len() - 2]
                        } else {
                            v.as_str()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("_")
            };
            let mut name = stem.clone();
            let mut i = 0;
            while used
                .get(&name)
                .is_some_and(|x| *x != &m.tex || stem.is_empty() && name != stem)
            {
                i += 1;
                name = format!("{stem}_{i}")
            }
            used.insert(name.clone(), &m.tex);
            self.mtl += &format!("newmtl {name}\n\tillum 3\n");
            for (k, l) in [(0, "map_Kd"), (2, "map_bump")] {
                if let Some(tex) = m.tex.get(&k) {
                    self.mtl += &format!("\t{l} textures/{tex}.dds\n");
                }
            }
            names.push(name);
        }
        let (mut ms, mut gs) = (IndexMap::new(), IndexMap::new());
        for (m, g) in self.fmat.iter_mut().zip(&mut self.fgrp) {
            *m = u16::try_from(ms.insert_full(names.get(*m as usize).ok_or(Invalid)?, ()).0)
                .map_err(|_| Invalid)?;
            *g = gs
                .insert_full(groups.get(*g as usize).ok_or(Invalid)?, ())
                .0 as u32;
        }
        self.mats = ms.into_keys().cloned().collect();
        self.grps = gs.into_keys().cloned().collect();
        let keep: Vec<_> = self
            .grps
            .iter()
            .map(|s| !s.ends_with("_dmg") && !s.contains("_dmg_"))
            .collect();
        if keep.iter().any(|&v| v) {
            let mut n = 0;
            for i in 0..self.f.len() {
                if keep[self.fgrp[i] as usize] {
                    self.f[n] = self.f[i];
                    self.fgrp[n] = self.fgrp[i];
                    self.fmat[n] = self.fmat[i];
                    n += 1
                }
            }
            self.f.truncate(n);
            self.fgrp.truncate(n);
            self.fmat.truncate(n);
        }
        check(!self.f.is_empty())
    }
}
fn xyz(b: B, i: usize) -> Result<DVec3> {
    Ok(DVec3::new(b.f(i)?, b.f(i + 4)?, b.f(i + 8)?))
}
fn short(b: B, i: usize) -> Result<f64> {
    Ok(b.h(i)? as i16 as f64)
}
fn rounded(x: f64) -> f64 {
    (x * 10000.).round_ties_even() / 10000.
}
struct Geometry {
    off: DVec3,
    mul: DVec3,
    groups: Vec<String>,
    sk: HashMap<String, glam::DMat4>,
}
impl Geometry {
    fn append(
        &self,
        out: &mut Model,
        buf: &[Buffer],
        me: B,
        row: usize,
        node: usize,
        first: usize,
    ) -> Result<()> {
        let name = self.groups.get(node).ok_or(Invalid)?;
        for e in me
            .sub(me.u(row)?, 48 * me.u(row + 4)?)?
            .0
            .as_chunks::<48>()
            .0
            .iter()
            .map(|x| B(x))
        {
            let b = buf.get(e.u(16)?).ok_or(Invalid)?;
            let (t, mut o) = *b.ch.get(&(0, 0)).ok_or(Invalid)?;
            let mut uv = b.ch.get(&(3, 0)).copied();
            // Legacy export offsets affect fit samples.
            if first > 0 && b.ch.contains_key(&(3, 8)) && t == 10 {
                o = 12;
                uv = Some((6, 24))
            } else if b.ch.contains_key(&(3, 2)) && b.ch.contains_key(&(3, 3)) && o == 8 && t == 10
            {
                o = 4;
                uv = Some((6, 0))
            }
            let (sv, nv, si, nf, bv) = (e.u(28)?, e.u(32)?, e.u(36)?, e.u(40)?, e.u(44)?);
            let base = out.v.len();
            check(base + nv <= 6000000 && out.f.len() + nf <= 6000000)?;
            for v in
                b.v.sub((sv + bv) * b.stride, nv * b.stride)?
                    .0
                    .chunks_exact(b.stride)
                    .map(B)
            {
                let mut p = match t {
                    10 => {
                        DVec3::new(short(v, o)?, short(v, o + 2)?, short(v, o + 4)?) / 32768.
                            * self.mul
                            + self.off
                    }
                    2 | 3 => xyz(v, o)?,
                    _ => return Err(Invalid),
                };
                if first == 0
                    && let Some(m) = self.sk.get(name)
                {
                    p = m.transform_point3(p)
                }
                let [u, w] = match uv {
                    None => [0.; 2],
                    Some((6, x)) => [short(v, x)? / 4096., short(v, x + 2)? / 4096.],
                    Some((1, x)) => [v.f(x)?, v.f(x + 4)?],
                    Some((_, x)) => [
                        half::f16::from_bits(v.h(x)? as u16).to_f64(),
                        half::f16::from_bits(v.h(x + 2)? as u16).to_f64(),
                    ],
                };
                check(u.is_finite() && w.is_finite())?;
                out.v.push([p.x, p.y, -p.z].map(rounded));
                out.vt.push([rounded(u), rounded(1. - w)]);
            }
            let idx = |x: u32| -> Result<u32> {
                let j = (x as usize).checked_sub(sv).ok_or(Invalid)?;
                check(j < nv)?;
                Ok((base + j) as u32)
            };
            let mat = u16::try_from(first + e.u(8)?).map_err(|_| Invalid)?;
            for f in b
                .idx
                .get(si..si + nf * 3)
                .ok_or(Invalid)?
                .as_chunks::<3>()
                .0
            {
                out.f.push([idx(f[0])?, idx(f[2])?, idx(f[1])?]);
                out.fgrp.push(node as u32);
                out.fmat.push(mat);
            }
        }
        Ok(())
    }
}
pub fn model(game: &Path, name: &str) -> Result<Model> {
    let paths = units(game)?;
    let pack = Pack::open(
        paths
            .get(name)
            .ok_or_else(|| Error::Message(format!("Install War Thunder model {name}")))?,
    )?;
    let mut r = pack.get(MODEL, name).ok_or(Invalid)?;
    let size = r.next()?;
    let header = r.take(16)?;
    check(header.u(0)? == 0xffffffff && header.u(12)? >> 29 == 6)?;
    let data = desc(game)?;
    let desc = Desc::new(B(&data))?;
    let mut out = Model {
        materials: desc.mats(name, "matR")?,
        ..Default::default()
    };
    let block = r.block()?;
    let buf = buffers(B(&block), header.u(12)? & 0x1fffffff)?;
    let dump = r.take(size)?;
    let n = r.next()?;
    let nd = r.take(n)?;
    let mut groups = vec![];
    check(nd.u(4)? == nd.u(20)? && nd.u(4)? <= 65536)?;
    for i in 0..nd.u(4)? {
        let j = nd.h(nd.u(16)? + 2 * i)?;
        if groups.len() <= j {
            groups.resize(j + 1, String::new())
        }
        let s = nd.str(nd.ptr(nd.u(0)? + 8 * i)?)?;
        check(s.len() <= 1024)?;
        groups[j] = s.into();
    }
    let sk = pack
        .get(SKEL, &format!("{name}_skeleton"))
        .map(skeleton)
        .transpose()?
        .unwrap_or_default();
    let geo = Geometry {
        off: xyz(dump, 40)?,
        mul: xyz(dump, 56)?,
        groups,
        sk,
    };
    let mut skins = 0;
    check(dump.u(4)? <= 256)?;
    for i in 0..dump.u(4)? {
        let sc = r.take(dump.u(dump.u(0)? + 16 * i)?)?;
        for rig in sc
            .sub(sc.u(0)?, sc.u(4)? * 32)?
            .0
            .as_chunks::<32>()
            .0
            .iter()
            .map(|x| B(x))
        {
            let me = r.take(rig.u(0)?)?;
            if i == 0 {
                let node = rig.u(24)?;
                geo.append(&mut out, &buf, me, 0, node, 0)?;
                if me.u(32)? >> 31 == 0 {
                    geo.append(&mut out, &buf, me, 16, node, 0)?;
                }
            }
        }
        if i == 0 {
            skins = sc.u(20)?;
            if skins == 0 {
                break;
            }
        }
    }
    drop(buf);
    drop(block);
    if skins > 0 {
        check(r.take(8)?.u(0)? > 0)?;
        let skip = r.take(8)?.u(4)?;
        r.take(skip)?;
        let h = r.take(16)?;
        check(h.u(0)? == 0xffffffff && h.u(12)? >> 29 == 6)?;
        let block = r.block()?;
        let buf = buffers(B(&block), h.u(12)? & 0x1fffffff)?;
        let first = out.materials.len();
        out.materials.extend(desc.mats(name, "matS")?);
        let z = limited(flate2::read::ZlibDecoder::new(r.0), 64 << 20)?;
        let mut z = B(&z);
        let nodes = z.take(skins * 4)?;
        let sizes = z.take(skins * 8)?;
        for i in 0..skins {
            let me = z.take(sizes.u(8 * i)? & 0x3fffffff)?;
            geo.append(&mut out, &buf, me, 56, nodes.u(i * 4)?, first)?
        }
    }
    out.finish(&geo.groups)?;
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sequence() {
        let b = [0xd1, 0, 4, 4, 2, 0, 0, 0, 0];
        assert_eq!(indices(B(&b), 4).unwrap(), [0, 1, 2, 1]);
        for n in 0..b.len() {
            assert!(indices(B(&b[..n]), 4).is_err())
        }
    }
}
