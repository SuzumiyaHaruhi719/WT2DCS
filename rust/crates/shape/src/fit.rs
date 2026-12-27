use super::*;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;

type Matrix = [[f64; 4]; 4];
fn transform(m: &Matrix, p: DVec3) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|i| {
        let [a, b, c, d] = m[i];
        DVec3::new(a, b, c).dot(p) + d
    }))
}
#[derive(Deserialize)]
pub struct Fit {
    #[serde(skip)]
    pub nudges: Vec<serde_json::Value>,
    xf: Matrix,
    warp: Option<Warp>,
    #[serde(default)]
    part_xf: HashMap<String, Matrix>,
    made_for: Option<[usize; 2]>,
    back_p50_mm: f64,
}
#[derive(Deserialize, serde::Serialize)]
pub struct Warp {
    pub o: [f64; 3],
    pub c: f64,
    pub n: [usize; 3],
    pub u: Vec<f64>,
}
fn basis(t: f64) -> [f64; 4] {
    let a = t * t;
    let b = a * t;
    [
        (1. - t).powi(3) / 6.,
        (3. * b - 6. * a + 4.) / 6.,
        (-3. * b + 3. * a + 3. * t + 1.) / 6.,
        b / 6.,
    ]
}
impl Warp {
    pub fn nodes(&self, p: DVec3) -> ([usize; 3], [[f64; 4]; 3]) {
        let q = (p - DVec3::from(self.o)) / self.c;
        let v: [f64; 3] = std::array::from_fn(|i| q[i].clamp(0., self.n[i] as f64 - 3.000001));
        (v.map(|x| x as usize), v.map(|x| basis(x.fract())))
    }
    pub fn shift(&self, p: DVec3) -> DVec3 {
        let ([a, b, c], [x, y, z]) = self.nodes(p);
        let mut r = DVec3::ZERO;
        for (i, f) in x.into_iter().enumerate() {
            for (j, g) in y.into_iter().enumerate() {
                let start = (((a + i) * self.n[1] + b + j) * self.n[2] + c) * 3;
                for (k, h) in z.into_iter().enumerate() {
                    r += DVec3::from_slice(&self.u[start + 3 * k..]) * (f * g * h)
                }
            }
        }
        r
    }
}
impl Fit {
    pub fn matches_models(&self, models: [usize; 2]) -> bool {
        self.made_for.is_some_and(|counts| {
            counts
                .into_iter()
                .zip(models)
                .all(|(a, b)| (a.abs_diff(b) as f64) < a as f64 * 0.12)
        })
    }
    pub fn read_gz(src: impl Read) -> Result<Self> {
        let mut buf = Vec::new();
        flate2::read::GzDecoder::new(src)
            .take(32 << 20)
            .read_to_end(&mut buf)?;
        Self::read(&buf)
    }
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let fit: Self = serde_json::from_slice(bytes)?;
        if fit.back_p50_mm > 60.
            || fit.warp.as_ref().is_some_and(|w| {
                w.c <= 0.
                    || w.n.iter().any(|&x| x < 4)
                    || w.n.iter().try_fold(3usize, |a, &b| a.checked_mul(b)) != Some(w.u.len())
            })
        {
            return Err(Error::Fit);
        }
        Ok(fit)
    }
    pub fn moved(&self, name: &str) -> bool {
        self.part_xf.contains_key(name)
    }
    pub fn place(&self, v: [f64; 3]) -> DVec3 {
        let p = transform(&self.xf, DVec3::from(v));
        p + self.warp.as_ref().map_or(DVec3::ZERO, |w| w.shift(p))
    }
}
pub fn materials(mtl: &str) -> Vec<String> {
    let skip=Regex::new(r"(?i)glass|gunfire|enginefire|flame|afterburn|blur|prop_side|balloon|decal|shadow|cockpit|seat|pilot|net_|light|lamp|propmask|rottex|jet_flame|_rb\d*(_|$)|prop_circle").expect("material pattern");
    let mut out = vec![];
    let mut name = "";
    for line in mtl.lines() {
        if let Some(m) = line.strip_prefix("newmtl ") {
            name = m.trim()
        } else if line.trim_start().starts_with("map_Kd")
            && !name.is_empty()
            && !skip.is_match(&name.to_lowercase().replace("cubemap_blur", ""))
            && !out.iter().any(|x| x == name)
        {
            out.push(name.to_string())
        }
    }
    out
}
fn prune(
    card: Option<&Card>,
    f: &mut Vec<Face>,
    names: &[String],
    drop: &serde_json::Value,
) -> Result<()> {
    let Some(pattern) = drop[0].as_str() else {
        return Ok(());
    };
    let re = Regex::new(pattern)?;
    let mut remove: Vec<_> = names.iter().map(|x| re.is_match(x)).collect();
    if drop.as_array().is_some_and(|v| v.len() == 2) {
        let p: Vec<_> = f.iter().map(|x| x.raw).collect();
        let s = Cast::new(card, &p, &[])?;
        let mut area = vec![[0f32; 2]; names.len()];
        let mut points = vec![];
        for x in f.iter().filter(|x| remove[x.part as usize]) {
            let n = normal(x.raw).as_dvec3();
            let c = center(x.raw).as_dvec3();
            points.extend([(c, n), (c, -n)])
        }
        for (x, r) in f
            .iter()
            .filter(|x| remove[x.part as usize])
            .zip(open_at(&s, &points, 3., false)?.as_chunks::<2>().0.iter())
        {
            let a = &mut area[x.part as usize];
            let w = cross(x.raw).length();
            a[0] += w;
            if r[0].max(r[1]) > 0.4 {
                a[1] += w
            }
        }
        for (v, [total, seen]) in remove.iter_mut().zip(area) {
            *v = seen < 0.1 * total
        }
    }
    f.retain(|x| !remove[x.part as usize]);
    if drop[1] == true {
        let p: Vec<_> = f.iter().map(|x| x.raw).collect();
        let s = Cast::new(card, &p, &[])?;
        let mut visible = vec![false; p.len()];
        for b in [
            [1. / 3.; 3],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ] {
            let ids: Vec<_> = (0..p.len()).filter(|&i| !visible[i]).collect();
            let pts: Vec<_> = ids
                .iter()
                .flat_map(|&i| {
                    let [x, y, z] = p[i];
                    let c = (x * b[0] + y * b[1] + z * b[2]).as_dvec3();
                    let n = normal(p[i]).as_dvec3();
                    [(c, n), (c, -n)]
                })
                .collect();
            for (i, r) in ids
                .into_iter()
                .zip(open_at(&s, &pts, 3., false)?.as_chunks::<2>().0.iter())
            {
                visible[i] = r[0].max(r[1]) > 0.12
            }
        }
        let mut k = visible.into_iter();
        f.retain(|_| k.next() == Some(true));
    }
    Ok(())
}
pub(super) fn placed(
    card: Option<&Card>,
    fit: &Fit,
    w: &wt_read::Model,
    d: usize,
    names: &[String],
    key: &str,
) -> Result<Vec<Face>> {
    if fit.made_for.is_some() && !fit.matches_models([d, w.f.len()]) {
        return Err(Error::Fit);
    }
    let pod = Regex::new(
        r"(?i)(^|_)pod(_|\d|$)|gun_?pod|bazooka|kopio|kinzal|mercury|a_a49e|cannon_r\d|210mm_tube|suu_23|sppu",
    )?;
    let ids: Vec<_> = w
        .mats
        .iter()
        .map(|m| {
            names
                .iter()
                .position(|x| x == m)
                .filter(|_| !pod.is_match(m))
        })
        .collect();
    let skip: Vec<_> = w
        .grps
        .iter()
        .map(|x| x.contains("_dmg") || pod.is_match(x))
        .collect();
    let v: Vec<_> = w.v.par_iter().map(|&p| fit.place(p)).collect();
    let mut faces = Vec::with_capacity(w.f.len());
    for (i, t) in w.f.iter().enumerate() {
        let part = w.fgrp[i];
        let Some(id) = ids[w.fmat[i] as usize] else {
            continue;
        };
        if skip[part as usize] {
            continue;
        }
        let p = t.map(|j| v[j as usize]);
        faces.push(Face {
            p,
            raw: p.map(|x| x.as_vec3()),
            uv: t.map(|j| DVec2::from(w.vt[j as usize])),
            part,
            id: id as u16,
            ..Default::default()
        })
    }
    prune(card, &mut faces, &w.grps, &dcs_read::airframes().drop[key])?;
    let xf: Vec<_> = w.grps.iter().map(|x| fit.part_xf.get(x)).collect();
    for x in &mut faces {
        if let Some(m) = xf[x.part as usize] {
            x.p = x.p.map(|p| transform(m, p))
        }
    }
    Ok(faces)
}
pub(super) fn nudge(
    p: &mut [[DVec3; 3]],
    part: &[u32],
    names: &[String],
    key: &str,
    extra: &[serde_json::Value],
) -> Result<()> {
    for step in dcs_read::airframes().nudge[key]
        .as_array()
        .into_iter()
        .flatten()
        .chain(extra)
    {
        let re = Regex::new(step[0].as_str().ok_or(Error::Fit)?)?;
        let [full, zero, z0, z1]: [f64; 4] = serde_json::from_value(step[1].clone())?;
        let d = DVec3::from(serde_json::from_value::<[f64; 3]>(step[2].clone())?);
        let band = step
            .get(3)
            .map(|b| serde_json::from_value::<[f64; 4]>(b.clone()))
            .transpose()?;
        if band.map_or(full == zero, |[a, b, c, e]| a == b || c == e) {
            return Err(Error::Fit);
        }
        for (t, &g) in p.iter_mut().zip(part) {
            if re.is_match(&names[g as usize]) {
                for v in t {
                    let a = if let Some([a, b, c, e]) = band {
                        ((v.x - a) / (b - a)).min((e - v.x) / (e - c))
                    } else if v.z > z0 && v.z < z1 {
                        (zero - v.x) / (zero - full)
                    } else {
                        0.
                    };
                    *v += d * a.clamp(0., 1.)
                }
            }
        }
    }
    Ok(())
}
#[test]
fn livery_nudge_after_placement() {
    let mut triangle = [[DVec3::new(0.5, 0., 0.); 3]];
    nudge(
        &mut triangle,
        &[0],
        &["Wing".into()],
        "test",
        &[serde_json::json!(["Wing", [0, 1, -1, 1], [0, 2, 0]])],
    )
    .expect("livery nudge");
    assert_eq!(triangle[0][0].y, 1.);
}
#[test]
fn lattice_partition() {
    for f in [0., 0.2, 0.8, 1.] {
        assert!((basis(f).iter().sum::<f64>() - 1.).abs() < 1e-12)
    }
}
