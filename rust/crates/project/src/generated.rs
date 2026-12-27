use super::*;
use gpu::{Scene, wgpu};
use std::sync::LazyLock;
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Span {
    origin: Vec3,
    start: u32,
    step: Vec3,
    end: u32,
    n: Vec3,
    bounds: u32,
}
fn spans(s: &[Sample], p: &[Point]) -> Vec<Span> {
    let mut out = vec![];
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1;
        while j < s.len() && j - i < 64 && s[j].face == s[i].face && s[j].px == s[j - 1].px + 1 {
            if j > i + 1 {
                let a = Vec2::from(s[i].b);
                let b = Vec2::from(s[j - 1].b);
                let c = Vec2::from(s[j].b);
                if ((b - a) / (j - i - 1) as f32 - (c - b)).abs().max_element() > 2e-6 {
                    break;
                }
            }
            j += 1
        }
        out.push(Span {
            start: i as u32,
            end: j as u32,
            bounds: 0,
            origin: p[i].p,
            step: (p[j - 1].p - p[i].p) / (j - i - 1).max(1) as f32,
            n: p[i].n,
        });
        i = j
    }
    out
}
// One thread per ray. Because a span has at most 64 rays, the spare word
// of the first G spans can index all G workgroups, even at texture seams.
fn index_spans(batch: &mut [Span]) -> u32 {
    let start = batch[0].start;
    let groups = (batch[batch.len() - 1].end - start).div_ceil(64);
    let mut j = 0;
    for g in 0..groups {
        let first = start + g * 64;
        while batch[j].end <= first {
            j += 1
        }
        let lo = j;
        while j + 1 < batch.len() && batch[j].end < first + 64 {
            j += 1
        }
        batch[g as usize].bounds = (j as u32) << 16 | lo as u32;
    }
    groups
}

#[test]
fn groups_cover_spans() {
    let mut start = 100;
    let mut v: Vec<_> = [4, 64, 1, 2, 36, 64, 2]
        .into_iter()
        .map(|n| {
            let a = Span {
                start,
                end: start + n,
                ..bytemuck::Zeroable::zeroed()
            };
            start += n;
            a
        })
        .collect();
    assert_eq!(index_spans(&mut v), 3);
    for (s, (lo, hi)) in v.iter().zip([(0, 1), (1, 5), (5, 6)]) {
        assert_eq!(s.bounds, lo | (hi << 16))
    }
}
pub(super) fn primary(
    card: &Card,
    w: &Scene,
    d: &Scene,
    s: &[Sample],
    p: &[Point],
    wt: &Placed,
) -> Result<(Vec<Hit>, Vec<Hit>)> {
    static SOURCE: LazyLock<String> =
        LazyLock::new(|| format!("{}\n{}", gpu::TRACE, include_str!("span.wgsl")));
    let mut hits = [Vec::with_capacity(s.len()), Vec::with_capacity(s.len())];
    // Each span covers at most 64 hits in each of the two output planes.
    let cap = (card.limits.max_storage_buffer_binding_size as usize / (64 * 32))
        .min(card.limits.max_compute_workgroups_per_dimension as usize)
        .min(32768);
    if cap == 0 {
        return Err(gpu::Error::Limit.into());
    }
    for batch in spans(s, p).chunks_mut(cap) {
        let groups = index_spans(batch);
        let input = card.storage(batch)?;
        let first = batch[0].start;
        let n = batch[batch.len() - 1].end - first;
        let output = card.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: n as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for (k, scene) in [w, d].into_iter().enumerate() {
            let [nodes, triangles] = scene.geometry();
            let mut constants = [0u32; 24];
            constants[18] = 1;
            constants[20] = first;
            constants[21] = n;
            constants[22] = k as u32;
            let params = card.storage(&constants)?;
            card.dispatch(
                &SOURCE,
                "span",
                &[nodes, triangles, &input, &params, &output],
                [groups, 1, 1],
            )?;
        }
        let both = card.read::<Hit>(&output)?;
        let (wt, dcs) = both.split_at(n as usize);
        hits[0].extend_from_slice(wt);
        hits[1].extend_from_slice(dcs);
    }
    let [mut hits, thickness] = hits;
    if wt.skin_only() {
        // The skin ray can change the result only if the full ray struck a store.
        let mut ids = vec![];
        let mut rays = vec![];
        for (i, v) in hits.iter().enumerate() {
            if v.found() && wt.store[v.face as usize] {
                ids.push(i);
                let x = p[i];
                rays.push(ray(x.p + x.n * 0.12, -x.n, 0.36))
            }
        }
        for (i, v) in ids.into_iter().zip(w.cast(
            &rays,
            Query::First,
            gpu::Filter {
                exclude: 1,
                ..Default::default()
            },
        )?) {
            if v.found()
                && (v.t - 0.12).abs() < 0.06
                && wt.n[v.face as usize].dot(p[i].n).abs() > 0.6
            {
                hits[i] = v
            }
        }
    }
    Ok((hits, thickness))
}

// BVH leaves sort vertices for coincident sheets. Index the existing
// geometry by face instead of uploading both million-face poses again.
pub(super) fn poses(
    card: &Card,
    scenes: &[Cast; 2],
    poses: &[shape::Pose; 2],
) -> Result<[wgpu::Buffer; 2]> {
    let index = |i: usize| -> Result<wgpu::Buffer> {
        let Cast::Gpu(scene) = &scenes[i] else {
            return Err(gpu::Error::NoCard.into());
        };
        let [_, triangles] = scene.geometry();
        let table = chain::upload(card, poses[i].n.len(), |j| {
            poses[i].n[j].extend(0.).to_array()
        })?;
        card.dispatch(
            include_str!("index.wgsl"),
            "index_faces",
            &[triangles, &table],
            // Spatial splits can put a face into more than one leaf.
            [(triangles.size() / 64).div_ceil(64) as u32, 1, 1],
        )?;
        Ok(table)
    };
    Ok([index(0)?, index(1)?])
}
