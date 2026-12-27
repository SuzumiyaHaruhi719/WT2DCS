//! Run on scratch fixtures exported with fixtures.py. Only fixture copies are writable.
//! verify TAG [gpu index|cpu]. Returns the RGB files to their original state.
use gpu::Card;
use memmap2::{Mmap, MmapMut};
use repair::*;
use serde::Deserialize;
use soup::Mesh;
use std::{env, fs::File, io::Write, path::Path, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
struct Names {
    mats: Vec<String>,
    parts: Vec<String>,
}
#[derive(Deserialize)]
struct Pic(String, usize, usize);
#[derive(Deserialize)]
struct Data {
    wt: Names,
    dcs: Names,
    paints: Vec<(Pic, usize)>,
    pics: Vec<(Pic, Vec<String>)>,
    stocks: Vec<Option<Pic>>,
    blank: Vec<String>,
}
fn map(name: &str) -> std::io::Result<Mmap> {
    // The exporter has exited and these fixtures are private to the test.
    unsafe { Mmap::map(&File::open(name)?) }
}
fn read<T: bytemuck::Pod>(s: &str) -> Result<Vec<T>> {
    let data = map(s)?;
    let bytes = bytemuck::try_cast_slice(&data).map_err(|_| "bad array")?;
    Ok(bytes.to_vec())
}
fn mesh(n: Names, k: &str) -> Result<Mesh> {
    Ok(Mesh {
        mats: n.mats,
        parts: n.parts,
        p: read(&format!("{k}p"))?,
        uv: read(&format!("{k}uv"))?,
        uv1: if k == "d" { read("duv1")? } else { vec![] },
        mat: read(&format!("{k}mat"))?,
        part: read(&format!("{k}part"))?,
        hidden: if k == "d" {
            map("dhid")?.iter().map(|&x| x != 0).collect()
        } else {
            vec![]
        },
    })
}
fn peak() -> usize {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::{ProcessStatus::*, Threading::GetCurrentProcess};
        let mut c = PROCESS_MEMORY_COUNTERS::default();
        if GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut c,
            size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
        .is_ok()
        {
            return c.PeakPagefileUsage;
        }
    }
    0
}
fn image<'a>(p: &Pic, b: &'a Mmap) -> Image<'a> {
    Image {
        width: p.1,
        height: p.2,
        pixels: bytemuck::cast_slice(b),
    }
}
fn main() -> Result<()> {
    let tag = env::args().nth(1).ok_or("provide fixture folder")?;
    let adapter = env::args().nth(2).unwrap_or_default();
    let close_only = env::args().nth(3).as_deref() == Some("--close");
    env::set_current_dir(Path::new(&tag))?;
    let data: Data = serde_json::from_reader(File::open("scene.json")?)?;
    let wt = mesh(data.wt, "w")?;
    let dcs = mesh(data.dcs, "d")?;
    let mut wm = vec![Material::default(); wt.mats.len()];
    let mut dm: Vec<_> = dcs
        .mats
        .iter()
        .map(|m| Material {
            blank: data.blank.contains(m),
            ..Default::default()
        })
        .collect();
    let alpha = if Path::new("alpha").exists() {
        Some(map("alpha")?)
    } else {
        None
    };
    for (i, (_, idx)) in data.paints.iter().enumerate() {
        wm[*idx].texture = Some(i)
    }
    for (i, (p, mats)) in data.pics.iter().enumerate() {
        for (j, name) in dcs.mats.iter().enumerate() {
            if mats.contains(name) {
                if p.0 == "decal" {
                    dm[j].decal = true
                } else {
                    dm[j].texture = Some(i)
                }
            }
        }
    }
    let paints: Vec<_> = data
        .paints
        .iter()
        .map(|(p, _)| map(&p.0))
        .collect::<std::io::Result<_>>()?;
    let paints: Vec<_> = paints
        .iter()
        .zip(&data.paints)
        .map(|(b, (p, _))| image(p, b))
        .collect();
    let stock: Vec<_> = data
        .stocks
        .iter()
        .map(|a| a.as_ref().map(|p| map(&p.0)).transpose())
        .collect::<std::io::Result<_>>()?;
    let mut raw: Vec<_> = data
        .pics
        .iter()
        .map(|(p, _)| {
            let f = File::options().write(true).read(true).open(&p.0)?;
            // Only the exporter's scratch copies, never original PNGs.
            unsafe { MmapMut::map_mut(&f) }
        })
        .collect::<std::io::Result<_>>()?;
    let mut pics: Vec<_> = raw
        .iter_mut()
        .enumerate()
        .map(|(i, b)| {
            let p = &data.pics[i].0;
            Texture {
                width: p.1,
                height: p.2,
                pixels: bytemuck::cast_slice_mut(b),
                stock: data.stocks[i]
                    .as_ref()
                    .zip(stock[i].as_ref())
                    .map(|(p, b)| image(p, b)),
                alpha: if p.0 == "decal" {
                    alpha.as_deref()
                } else {
                    None
                },
            }
        })
        .collect();
    let card = if adapter == "cpu" {
        None
    } else {
        let cards = Card::adapters(false);
        for (i, c) in cards.iter().enumerate() {
            eprintln!("{i} {} {:?}", c.get_info().name, c.get_info().backend)
        }
        Some(Card::open(
            cards
                .get(adapter.parse::<usize>().unwrap_or(0))
                .ok_or("adapter")?,
            None,
        )?)
    };
    let mut log = vec![];
    let begin = Instant::now();
    let mut graphics = 0;
    let mut observe = |d: Decision| {
        let r = d.repair;
        eprintln!(
            "round {} {:.4} -> {:.4} chance {:.4} {} at {:?} t={:.2}",
            r.round,
            r.before,
            r.after,
            r.chance,
            d.accepted,
            r.place,
            begin.elapsed().as_secs_f32()
        );
        log.push((serde_json::json!({"round":r.round,"near":d.near,"texture":r.texture,"texels":r.texels,"place":r.place.to_array(),"view":r.view.to_array(),"chance":r.chance,"features":d.features.as_slice(),"scores":d.scores,"take":d.accepted,"before":r.before,"after":r.after}),d.panels.clone(),if d.accepted{Some((r.texture,d.changes.to_vec()))}else{None}));
    };

    let result = std::thread::scope(|s| {
        let (done, stop) = std::sync::mpsc::channel::<()>();
        let graphics = &mut graphics;
        let card = &card;
        let poll = s.spawn(move || {
            loop {
                if let Some((_, usage)) = card.as_ref().and_then(Card::memory) {
                    *graphics = (*graphics).max(usage)
                }
                if !matches!(
                    stop.recv_timeout(std::time::Duration::from_millis(25)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
        });
        let result = improve_rounds(
            card.as_ref(),
            Model {
                mesh: &wt,
                materials: &wm,
                double_sided: false,
            },
            &paints,
            Model {
                mesh: &dcs,
                materials: &dm,
                double_sided: false,
            },
            &mut pics,
            if close_only { 0 } else { 3 },
            2,
            |_| Ok(None),
            &mut observe,
        );
        drop(done);
        let _ = poll.join();
        result
    });
    let elapsed = begin.elapsed().as_secs_f64();
    for (_, _, q) in log.iter().rev() {
        if let Some((i, changes)) = q {
            for c in changes {
                pics[*i].pixels[c.at] = c.was
            }
        }
    }
    let list = result?;
    println!(
        "{tag} {} repairs, {elapsed:.3}s commit {:.1} MiB graphics {:.1} MiB",
        list.len(),
        peak() as f64 / 1048576.,
        graphics as f64 / 1048576.
    );
    serde_json::to_writer(
        File::create("results.json")?,
        &log.iter().map(|q| &q.0).collect::<Vec<_>>(),
    )?;
    for (j, (_, p, q)) in log.iter().enumerate() {
        let mut out = std::io::BufWriter::new(File::create(format!("picture{j}.rgb"))?);
        for y in 0..200 {
            for panel in p {
                out.write_all(bytemuck::cast_slice(&panel[y * 200..y * 200 + 200]))?
            }
        }
        if let Some((_, changes)) = q {
            let mut out = std::io::BufWriter::new(File::create(format!("changes{j}.bin"))?);
            for c in changes {
                out.write_all(&(c.at as u32).to_le_bytes())?;
                out.write_all(&c.new)?
            }
        }
    }
    Ok(())
}
