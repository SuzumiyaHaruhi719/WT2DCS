//! EDM v8/v10, following edmlib and edm_dump.Fast. Evaluate animation at the requested pose.
use super::*;
use glam::{DMat4, DQuat, DVec2, DVec3, DVec4, Vec2};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Default, Serialize, Clone)]
pub struct Material {
    pub tex: BTreeMap<usize, String>,
    pub uvch: BTreeMap<usize, i32>,
    pub visible: bool,
    pub tris: usize,
    pub blending: u8,
    pub culling: u8,
    pub shader: String,
}
pub type Inventory = IndexMap<String, Material>;
#[derive(Default, Serialize)]
pub struct Stats {
    pub nodes: usize,
    pub lod_skipped: usize,
    pub damage_named: usize,
    pub tris: usize,
    pub hidden_doubles: usize,
    pub enclosed: usize,
    pub blind: usize,
    pub kept: usize,
}
#[derive(Default)]
pub struct Aircraft {
    pub mesh: soup::Mesh,
    pub ctl: Vec<bool>,
    pub mats: Inventory,
    pub note: Stats,
    pub(crate) p: Vec<[DVec3; 3]>,
    pub(crate) uv: Vec<[DVec2; 3]>,
}
#[derive(Default)]
struct Shader<'a> {
    name: String,
    channels: &'a [u8],
    mat: Material,
}
impl Shader<'_> {
    fn offset(&self, ch: usize, min: u8) -> Option<usize> {
        (*self.channels.get(ch)? >= min)
            .then(|| self.channels[..ch].iter().map(|&v| v as usize).sum())
    }
}
#[derive(Clone, Copy, Default)]
struct Node {
    m: DMat4,
    inv: DMat4,
    hidden: bool,
    ctl: bool,
    lod: bool,
    low: bool,
}
type Args = std::collections::BTreeMap<usize, f64>;
struct Reader<'a> {
    data: &'a [u8],
    table: Option<Vec<&'a [u8]>>,
}
fn text(b: &[u8]) -> String {
    encoding_rs::WINDOWS_1251
        .decode_without_bom_handling(b)
        .0
        .replace('\u{98}', "�")
}
fn word(b: &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(b.try_into().map_err(|_| Invalid)?) as usize)
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.data.split_off(..n).ok_or(Invalid)
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n)?;
        Ok(())
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u(&mut self) -> Result<usize> {
        word(self.take(4)?)
    }
    fn d(&mut self) -> Result<f64> {
        let x = f64::from_le_bytes(self.take(8)?.try_into().map_err(|_| Invalid)?);
        check(x.is_finite())?;
        Ok(x)
    }
    fn array<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut a = [0.; N];
        for v in &mut a {
            *v = self.d()?;
        }
        Ok(a)
    }
    fn mat(&mut self) -> Result<DMat4> {
        Ok(DMat4::from_cols_array(&self.array()?))
    }
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.u()?;
        self.take(n)
    }
    fn list(&mut self, size: usize) -> Result<()> {
        let n = self.u()?;
        self.skip(n * size)
    }
    fn string(&mut self) -> Result<&'a [u8]> {
        let s = if self.table.is_some() {
            let i = self.u()?;
            *self.table.as_ref().and_then(|t| t.get(i)).ok_or(Invalid)?
        } else {
            self.bytes()?
        };
        check(s.len() < 4096)?;
        Ok(s)
    }
    fn props(&mut self) -> Result<()> {
        for _ in 0..self.u()? {
            let kind = self.string()?;
            self.string()?;
            let size = match kind {
                b"model::Property<const char*>" => {
                    self.string()?;
                    continue;
                }
                b"model::Property<float>"
                | b"model::Property<unsigned int>"
                | b"model::ArgumentProperty"
                | b"model::AnimatedProperty<float>" => 4,
                b"model::Property<osg::Vec2f>" | b"model::AnimatedProperty<osg::Vec2f>" => 8,
                b"model::Property<osg::Vec3f>" | b"model::AnimatedProperty<osg::Vec3f>" => 12,
                b"model::Property<osg::Vec4f>" => 16,
                _ => return Err(Error::Message(text(kind))),
            };
            if kind.starts_with(b"model::Animated") {
                self.skip(4)?;
                self.list(size + 8)?
            } else {
                self.skip(size)?
            }
        }
        Ok(())
    }
    fn base(&mut self) -> Result<&'a [u8]> {
        let name = self.bytes()?;
        check(name.len() < 4096)?;
        self.skip(4)?;
        self.props()?;
        Ok(name)
    }
    fn shader(&mut self) -> Result<Shader<'a>> {
        let mut s = Shader::default();
        let mut tc = vec![];
        for _ in 0..self.u()? {
            match self.string()? {
                b"BLENDING" => s.mat.blending = self.byte()?,
                b"CULLING" => s.mat.culling = self.byte()?,
                b"VERTEX_FORMAT" => {
                    s.channels = self.bytes()?;
                    check(s.channels.len() <= 256)?
                }
                b"TEXTURE_COORDINATES_CHANNELS" => {
                    let n = self.u()?;
                    check(n <= 256)?;
                    for _ in 0..n {
                        tc.push((self.u()? as i32).max(-1));
                    }
                }
                b"MATERIAL_NAME" => s.mat.shader = text(self.string()?),
                b"NAME" => {
                    s.name = text(self.string()?.split(|&x| x == b'.').next().ok_or(Invalid)?)
                }
                b"TEXTURES" => {
                    let n = self.u()?;
                    check(n <= 256)?;
                    for _ in 0..n {
                        let index = self.u()?;
                        check(self.u()? == 0xffffffff)?;
                        s.mat.tex.insert(index, text(self.string()?));
                        self.skip(80)?;
                    }
                }
                b"UNIFORMS" | b"ANIMATED_UNIFORMS" => self.props()?,
                b"DEPTH_BIAS" | b"DAMAGE_TEXTURE_OFFSET" | b"Z_OFFSET" => self.skip(4)?,
                b"SHADOWS"
                | b"DECAL"
                | b"FLAT_COLOR_RENDERING"
                | b"HAS_ALPHA_CHANNEL"
                | b"DAMAGE_REQUIRED"
                | b"NIGHT_LIGHTING_ALPHA"
                | b"LIGHT_MAP" => self.skip(1)?,
                k => return Err(Error::Message(text(k))),
            }
        }
        for &i in s.mat.tex.keys() {
            if let Some(&v) = tc.get(i) {
                s.mat.uvch.insert(i, v);
            }
        }
        Ok(s)
    }
    fn key(&mut self, n: usize, rotation: bool, at: f64) -> Result<DVec4> {
        let mut last: Option<(f64, DVec4)> = None;
        let mut out = None;
        for _ in 0..n {
            let frame = self.d()?;
            let mut v = if rotation {
                DVec4::from_array(self.array()?)
            } else {
                DVec3::from_array(self.array()?).extend(0.)
            };
            if frame > at && out.is_none() {
                let mut value = v;
                if let Some((f, a)) = last {
                    let u = (at - f) / (frame - f + 1e-300);
                    if rotation && rotation_dot(a, v) < 0. {
                        v = -v
                    }
                    let th = if rotation {
                        rotation_dot(a, v).clamp(-1., 1.).acos()
                    } else {
                        0.
                    };
                    value = if th < 1e-6 {
                        a + (v - a) * u
                    } else {
                        (((1. - u) * th).sin() * a + (u * th).sin() * v) / th.sin()
                    };
                }
                out = Some(value);
            }
            last = Some((frame, v))
        }
        out.or_else(|| last.map(|x| x.1)).ok_or(Invalid)
    }
    fn node(&mut self, args: &Args) -> Result<Node> {
        let kind = self.string()?;
        self.base()?;
        let mut n = Node::default();
        match kind {
            b"model::Node" => {}
            b"model::TransformNode" => n.m = self.mat()?,
            b"model::Bone" => {
                n.m = self.mat()?;
                n.inv = self.mat()?
            }
            b"model::LodNode" => {
                n.lod = true;
                self.list(16)?
            }
            b"model::BillboardNode" => self.skip(154)?,
            b"model::ArgVisibilityNode" => {
                for _ in 0..self.u()? {
                    let arg = args.get(&self.u()?).copied().unwrap_or_default();
                    let mut visible = false;
                    for _ in 0..self.u()? {
                        let [a, b] = self.array()?;
                        visible |= a <= arg && arg < b
                    }
                    n.hidden |= !visible
                }
                let one = glam::Mat4::IDENTITY.to_cols_array();
                if self.data.starts_with(bytemuck::bytes_of(&one)) {
                    self.skip(64)?
                }
            }
            b"model::ArgAnimationNode"
            | b"model::ArgPositionNode"
            | b"model::ArgRotationNode"
            | b"model::ArgScaleNode"
            | b"model::ArgAnimatedBone" => {
                let m = self.mat()?;
                let mut pos = DVec3::from_array(self.array()?);
                let q1 = quat(DVec4::from_array(self.array()?));
                let q2 = quat(DVec4::from_array(self.array()?));
                let mut scale = DVec3::from_array(self.array()?);
                let mut rot = DMat4::IDENTITY;
                for typ in 0..3 {
                    for _ in 0..self.u()? {
                        let a = self.u()?;
                        if typ == 2 {
                            self.list(40)?
                        }
                        let count = self.u()?;
                        if count == 0 {
                            continue;
                        }
                        n.ctl |= typ < 2 && count > 1 && matches!(a, 9..=18 | 21);
                        let v =
                            self.key(count, typ == 1, args.get(&a).copied().unwrap_or_default())?;
                        match typ {
                            0 => pos += v.truncate(),
                            1 => rot *= quat(v),
                            _ => scale *= v.truncate(),
                        }
                    }
                }
                n.m = m
                    * DMat4::from_translation(pos)
                    * q1
                    * rot
                    * q2
                    * DMat4::from_scale(scale)
                    * q2.transpose();
                if kind == b"model::ArgAnimatedBone" {
                    n.inv = self.mat()?
                }
            }
            _ => return Err(Error::Message(text(kind))),
        }
        Ok(n)
    }
    fn graph(&mut self, args: &Args) -> Result<Vec<Node>> {
        let n = self.u()?;
        check(n <= 500000)?;
        let mut nodes = (0..n)
            .map(|_| self.node(args))
            .collect::<Result<Vec<_>>>()?;
        let parent = (0..n).map(|_| self.u()).collect::<Result<Vec<_>>>()?;
        let mut seen = vec![false; n];
        for (i, &p) in parent.iter().enumerate() {
            if p < n && nodes[p].lod {
                nodes[i].low = seen[p];
                seen[p] = true
            }
        }
        let mut state = vec![0; n];
        let mut stack = vec![];
        for i in 0..n {
            let mut k = i;
            while k < n && state[k] != 2 {
                check(state[k] == 0)?;
                state[k] = 1;
                stack.push(k);
                if parent[k] == k {
                    break;
                }
                k = parent[k];
            }
            while let Some(j) = stack.pop() {
                let p = parent[j];
                if p < n && p != j {
                    let a = nodes[p];
                    let b = &mut nodes[j];
                    b.m = a.m * b.m;
                    b.hidden |= a.hidden;
                    b.ctl |= a.ctl;
                    b.low |= a.low
                }
                state[j] = 2;
            }
        }
        Ok(nodes)
    }
    fn geometry(&mut self) -> Result<(&'a [u8], usize, &'a [u8], usize)> {
        let (n, s) = (self.u()?, self.u()?);
        check(s <= 256 && n <= 5000000)?;
        let v = self.take(n * 4 * s)?;
        let kind = self.byte()?;
        check(kind <= 2)?;
        let size = 1 << kind;
        let count = self.u()?;
        self.skip(4)?;
        Ok((v, s * 4, self.take(count * size)?, size))
    }
    fn extra(&mut self, kind: &[u8]) -> Result<()> {
        match kind {
            b"model::ShellNode" => {
                self.skip(4)?;
                self.bytes()?;
                self.geometry()?;
            }
            b"model::SegmentsNode" => {
                self.skip(4)?;
                self.list(24)?
            }
            b"model::LightNode" => {
                self.skip(5)?;
                self.props()?;
                self.skip(1)?
            }
            b"model::FakeOmniLightsNode" => {
                self.skip(20)?;
                self.list(48)?
            }
            b"model::FakeALSNode" => {
                self.skip(12)?;
                self.list(80)?
            }
            b"model::FakeSpotLightsNode" => {
                self.skip(8)?;
                self.list(20)?;
                let count = self.u()?;
                self.skip(count * 65)?;
                if let Some(t) = &self.table {
                    for k in 0..=count.min(341) {
                        if let Some(s) = self.data.get(12 * k..12 * k + 4)
                            && t.get(word(s)?).is_some_and(|s| s.starts_with(b"model::"))
                        {
                            self.skip(12 * k)?;
                            break;
                        }
                    }
                }
            }
            b"model::Connector" => self.skip(8)?,
            b"model::BillboardNode" => self.skip(154)?,
            _ => return Err(Error::Message(text(kind))),
        }
        Ok(())
    }
}
// W first, as in edmlib. Changing summation order flips the SA342G minigun by 180 degrees.
fn rotation_dot(a: DVec4, b: DVec4) -> f64 {
    a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z
}
fn quat(v: DVec4) -> DMat4 {
    if v == DVec4::ZERO {
        return DMat4::IDENTITY;
    }
    DMat4::from_quat(DQuat::from_array(v.normalize().to_array()))
}

fn float(v: &[u8], i: usize) -> Result<f64> {
    let x = f32::from_bits(word(v.get(4 * i..4 * i + 4).ok_or(Invalid)?)? as u32);
    check(x.is_finite())?;
    Ok(x as f64)
}
fn index(v: &[u8]) -> Result<usize> {
    match v {
        [a] => Ok(*a as usize),
        [a, b] => Ok(u16::from_le_bytes([*a, *b]) as usize),
        _ => word(v),
    }
}
struct Vertex {
    p: DVec3,
    uv: DVec2,
    uv1: Vec2,
    k: usize,
}
fn vertices(
    v: &[u8],
    stride: usize,
    s: &Shader,
    parents: &[Node],
    skin: bool,
) -> Result<Vec<Vertex>> {
    let o = s.offset(0, 3).ok_or(Invalid)?;
    let uv0 = s.offset(4, 2);
    let uv1 = s.offset(5, 2);
    let bw = s.offset(21, 1);
    v.chunks_exact(stride)
        .map(|x| {
            let p = DVec3::new(float(x, o)?, float(x, o + 1)?, float(x, o + 2)?);
            let uv = |at: Option<usize>| -> Result<DVec2> {
                if let Some(i) = at {
                    Ok(DVec2::new(float(x, i)?, 1. - float(x, i + 1)?))
                } else {
                    Ok(DVec2::NAN)
                }
            };
            let mut k = 0;
            let y = if skin {
                let mut weights = [0.; 4];
                if let Some(i) = bw {
                    for (j, w) in weights.iter_mut().enumerate().take(s.channels[21] as usize) {
                        *w = float(x, i + j)?
                    }
                }
                if weights.iter().sum::<f64>() < 1e-6 {
                    weights[0] = 1.
                }
                let sum = weights.iter().sum::<f64>();
                let mut y = DVec3::ZERO;
                for (j, &w) in weights.iter().enumerate() {
                    if w != 0. {
                        let idx = (*x.get(12 + j).ok_or(Invalid)? as usize).min(parents.len() - 1);
                        y += parents[idx].m.transform_point3(p) * (w / sum);
                    }
                }
                y
            } else {
                if parents.len() > 1 && s.channels[0] > 3 {
                    k = (float(x, o + 3)?.round_ties_even() as usize).min(parents.len() - 1)
                }
                parents[k].m.transform_point3(p)
            };
            check(y.is_finite() && y.abs().max_element() < 1e6)?;
            Ok(Vertex {
                p: DVec3::new(y.x, -y.z, y.y),
                uv: uv(uv0)?,
                uv1: uv(uv1)?.as_vec2(),
                k,
            })
        })
        .collect()
}
pub(crate) fn parse(data: &[u8], args: &Args) -> Result<Aircraft> {
    let mut r = Reader { data, table: None };
    check(r.take(3)? == b"EDM")?;
    let ver = index(r.take(2)?)?;
    check(matches!(ver, 8 | 10))?;
    if ver == 10 {
        let b = r.bytes()?;
        check(b.len() <= 32 << 20 && b.iter().filter(|&&v| v == 0).count() < 1000000)?;
        r.table = Some(b.split(|&x| x == 0).collect());
    }
    for _ in 0..2 {
        for _ in 0..r.u()? {
            r.string()?;
            r.skip(4)?;
        }
    }
    check(r.string()? == b"model::RootNode")?;
    r.base()?;
    r.skip(144 + usize::from(ver == 8))?;
    let n = r.u()?;
    check(n <= 65535)?;
    let mut strings = 0;
    let shaders = (0..n)
        .map(|_| {
            let s = r.shader()?;
            strings += s.name.len()
                + s.mat.shader.len()
                + s.mat.tex.values().map(String::len).sum::<usize>();
            check(strings <= 32 << 20)?;
            Ok(s)
        })
        .collect::<Result<Vec<_>>>()?;
    r.skip(8)?;
    let nodes = r.graph(args)?;
    let damage = regex::Regex::new(r"(?i)_dam(\b|_|\.|\d)|damage").expect("constant pattern");
    let mut out = Aircraft::default();
    let mesh = &mut out.mesh;
    let mut names = IndexMap::new();
    for _ in 0..r.u()? {
        let category = r.string()?;
        let count = r.u()?;
        check(count <= 100000)?;
        if category == b"RENDER_NODES" {
            out.note.nodes = count
        }
        for _ in 0..count {
            let kind = r.string()?;
            let raw = r.base()?;
            let skin = kind == b"model::SkinNode";
            if !skin && !matches!(kind, b"model::RenderNode" | b"model::NumberNode") {
                r.extra(kind)?;
                continue;
            }
            r.skip(4)?;
            let s = shaders.get(r.u()?).ok_or(Invalid)?;
            let np = r.u()?;
            check(np <= 100000)?;
            let mut parents = vec![];
            for _ in 0..np {
                let idx = r.u()?;
                let mut node = nodes.get(idx).copied().unwrap_or_default();
                if skin {
                    node.m *= node.inv
                } else {
                    r.skip(if np == 1 { 4 } else { 8 })?
                }
                parents.push(node);
            }
            if skin {
                r.skip(4)?
            }
            if np == 0 {
                parents.push(Node::default())
            }
            let (v, stride, indices, size) = r.geometry()?;
            if kind == b"model::NumberNode" {
                for _ in 0..np.max(1) {
                    let k = r.u()?;
                    check(k <= 64)?;
                    r.skip(16 * k)?
                }
            }
            if v.is_empty() || indices.is_empty() || category != b"RENDER_NODES" {
                continue;
            }
            let name = text(raw);
            let damaged = damage.is_match(&name);
            let inv = out
                .mats
                .entry(s.name.clone())
                .or_insert_with(|| s.mat.clone());
            inv.tex.extend(s.mat.tex.clone());
            inv.uvch.extend(s.mat.uvch.clone());
            if skin {
                parents[0].low = parents.iter().all(|p| p.low);
                parents[0].ctl = parents.iter().any(|p| p.ctl);
            }
            let n = indices.len() / (size * 3);
            check(out.p.len() + n <= 4000000)?;
            if parents.len() == 1 || skin {
                if parents[0].low {
                    out.note.lod_skipped += n;
                    continue;
                }
                if parents[0].hidden && damaged {
                    out.note.damage_named += n;
                    continue;
                }
            }
            let verts = vertices(v, stride, s, &parents, skin)?;
            let mut parts = BTreeMap::new();
            for t in indices.chunks_exact(3 * size) {
                let tri = [
                    index(&t[..size])?,
                    index(&t[size..2 * size])?,
                    index(&t[2 * size..])?,
                ];
                check(tri.iter().all(|&i| i < verts.len()))?;
                parts
                    .entry(verts[tri[0]].k)
                    .or_insert_with(Vec::new)
                    .push(tri);
            }
            for (k, idx) in parts {
                let w = parents[k];
                if w.low {
                    out.note.lod_skipped += idx.len();
                    continue;
                }
                if w.hidden && damaged {
                    out.note.damage_named += idx.len();
                    continue;
                }
                inv.tris += idx.len();
                inv.visible |= !w.hidden;
                let m = names.insert_full(&s.name, ()).0 as u16;
                let g = mesh.parts.len() as u32;
                strings += name.len();
                check(g < 100000 && strings <= 64 << 20)?;
                mesh.parts.push(if parents.len() == 1 || skin {
                    name.clone()
                } else {
                    format!("{name}#{k}")
                });
                for t in idx {
                    let uv = t.map(|i| verts[i].uv);
                    let shift = ((uv[0] + uv[1] + uv[2]) / 3. + DVec2::splat(1e-6)).floor();
                    out.p.push(t.map(|i| verts[i].p));
                    out.uv.push(uv.map(|v| v - shift));
                    mesh.uv1.push(t.map(|i| verts[i].uv1));
                    mesh.mat.push(m);
                    mesh.part.push(g);
                    mesh.hidden.push(w.hidden);
                    out.ctl.push(w.ctl);
                }
            }
        }
    }
    check(!out.p.is_empty())?;
    mesh.mats = names.into_keys().cloned().collect();
    out.note.tris = out.p.len();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolates_requested_pose() {
        let keys = [0_f64, 2., 0., 0., 1., 6., 0., 0.];
        let mut reader = Reader {
            data: bytemuck::cast_slice(&keys),
            table: None,
        };
        assert_eq!(reader.key(2, false, 0.25).expect("position key").x, 3.);
    }
    #[test]
    fn halfway_rotation() {
        let a = DVec4::new(-0.7, 1e-14, 0., 0.7);
        let b = DVec4::new(0.7, -1e-14, 0., 0.7);
        assert!(rotation_dot(a, b) < 0.);
    }
    #[test]
    fn corrupt_count_and_cut_nodes() {
        let mut data = Vec::from(&b"EDM\x08\0"[..]);
        data.extend(0u32.to_le_bytes());
        data.extend(0u32.to_le_bytes());
        data.extend(15u32.to_le_bytes());
        data.extend(b"model::RootNode");
        data.resize(data.len() + 12 + 145, 0);
        data.extend(0u32.to_le_bytes());
        data.extend([0; 8]);
        data.extend(200u32.to_le_bytes());
        let start = data.len();
        for _ in 0..200 {
            data.extend(11u32.to_le_bytes());
            data.extend(b"model::Node");
            data.extend([0; 12]);
        }
        for i in 0..200 {
            let at = start + i * 27;
            assert!(parse(&data[..at + 1], &Args::new()).is_err());
            data[at + 3] = ((i * 73) % 255 + 1) as u8;
            let mut r = Reader {
                data: &data[at..],
                table: None,
            };
            assert!(r.node(&Args::new()).is_err());
            data[at + 3] = 0;
        }
    }
}
