use super::*;
use crate::{finish::Layer, painter, progress::Progress};
use dcs_read::{Inventory, Targets};
use repair::{Image, Material, Model};
use soup::{Mesh, Rgb, Rgba};

pub struct Sheet {
    pub name: String,
    pub materials: Vec<String>,
    pub rgb: Rgb,
    pub alpha: Option<Vec<u8>>,
}
pub fn improve(
    card: Option<&gpu::Card>,
    d: &Mesh,
    w: &Mesh,
    skins: &paint::Skins,
    tg: &Targets,
    sheets: &mut [Sheet],
    progress: &Progress,
) -> Result<()> {
    if !sheets.iter().any(|s| s.alpha.is_none()) {
        return Ok(());
    }
    let mut paints = vec![];
    let wm = skins
        .iter()
        .map(|t| Material {
            texture: t.as_ref().map(|v| {
                paints.push(Image::from(&v.image));
                paints.len() - 1
            }),
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let dm = d
        .mats
        .iter()
        .map(|m| Material {
            texture: sheets
                .iter()
                .position(|s| s.alpha.is_none() && s.materials.contains(m)),
            blank: tg.blank.contains(m),
            decal: tg.decal.contains(m),
        })
        .collect::<Vec<_>>();
    let stocks: Vec<_> = sheets
        .iter()
        .map(|s| {
            (
                tg.textures.iter().find(|t| t.out == s.name),
                paint::Grid {
                    w: s.rgb.width as usize,
                    h: s.rgb.height as usize,
                },
            )
        })
        .collect();
    let load = |i: usize| match stocks[i] {
        (Some(t), g) => painter::stock(t, g).map_err(|e| repair::Error::Stock(e.to_string())),
        _ => Ok(None),
    };
    let mut pics = sheets
        .iter_mut()
        .map(|s| repair::Texture {
            width: s.rgb.width as usize,
            height: s.rgb.height as usize,
            pixels: &mut s.rgb.px,
            stock: None,
            alpha: s.alpha.as_deref(),
        })
        .collect::<Vec<_>>();
    let wt = Model {
        mesh: w,
        materials: &wm,
        double_sided: false,
    };
    let dcs = Model {
        mesh: d,
        materials: &dm,
        double_sided: false,
    };
    let mut last = std::time::Instant::now();
    let taken = repair::improve_with_progress(
        card,
        wt,
        &paints,
        dcs,
        &mut pics,
        repair::DEFAULT_ROUNDS,
        load,
        |_| {},
        |part| {
            if part == 1. || last.elapsed() >= std::time::Duration::from_millis(500) {
                progress.fraction(part);
                last = std::time::Instant::now();
            }
        },
    )?;
    eprintln!("accepted {} repairs", taken.len());
    for r in taken {
        eprintln!("{} {r:?}", sheets[r.texture].name)
    }
    Ok(())
}

/// The RoughMet line of every painted material. Pictures in `own` come with the
/// livery, the others are DCS's. Without a line the game would look for one
/// with the name of the new paint.
pub fn rough_lines(t: &Targets, sheets: &[(&str, &[String])], own: &[String]) -> Vec<String> {
    let mut lines = vec![];
    for (name, materials) in sheets {
        let made = own.iter().any(|n| n == name);
        let stock = t
            .textures
            .iter()
            .find(|x| x.out == *name)
            .and_then(|x| x.rough_name.as_ref());
        for m in *materials {
            if made {
                lines.push(format!(
                    "\t{{\"{m}\", ROUGHNESS_METALLIC, \"wt_{name}_RoughMet\", false}};"
                ))
            } else if let Some(s) = stock
                && !t.globals.iter().any(|g| g.0 == *m)
            {
                lines.push(format!("\t{{\"{m}\", ROUGHNESS_METALLIC, \"{s}\", true}};"))
            }
        }
    }
    lines
}
/// Write the RoughMet pictures and return the names of their textures.
pub fn finish(tg: &Targets, layers: &[Layer], dir: &Path) -> Result<Vec<String>> {
    let mut names = vec![];
    for l in layers {
        let Some(t) = tg.textures.iter().find(|t| t.out == l.name) else {
            continue;
        };
        let stock = t.rough.as_ref().and_then(|s| s.read().ok());
        if stock.is_none() && t.rough.is_some() {
            eprintln!(
                "Cannot read the stock RoughMet for {}. Keeping the existing finish.",
                l.name
            );
        }
        let file = format!("wt_{}_RoughMet.dds", l.name);
        if !convert::valid_name(&file) {
            return Err("Invalid DCS texture name".into());
        }
        let mut out = io::BufWriter::new(fs::File::create(dir.join(file))?);
        dds::write(&l.picture(stock)?, &mut out)?;
        out.flush()?;
        names.push(l.name.clone())
    }
    Ok(names)
}

fn description(t: &Targets, sheets: &[Sheet], rough: &[String], name: &str) -> String {
    let mut lines = vec![String::from("livery = {")];
    for s in sheets {
        let ch = if s.alpha.is_some() { 3 } else { 0 };
        for m in &s.materials {
            lines.push(format!("\t{{\"{m}\", {ch}, \"wt_{}\", false}};", s.name))
        }
    }
    for target in &t.textures {
        if target.skin && target.stock.is_none() && sheets.iter().any(|s| s.name == target.out) {
            lines.push(format!(
                "\t-- No readable stock for {}. Used the existing fill.",
                target.out
            ));
        }
    }
    let paints: Vec<_> = sheets
        .iter()
        .filter(|s| s.alpha.is_none())
        .map(|s| (s.name.as_str(), s.materials.as_slice()))
        .collect();
    let own = |m: &String| {
        paints
            .iter()
            .any(|(n, ms)| rough.iter().any(|r| r == n) && ms.contains(m))
    };
    lines.extend(rough_lines(t, &paints, rough));
    let mut off = t.doff.iter().collect::<BTreeSet<_>>();
    if !sheets.iter().any(|s| s.alpha.is_some()) {
        off.extend(&t.decal)
    }
    for m in off {
        lines.push(format!("\t{{\"{m}\", 3, \"empty\", true}};"))
    }
    for m in &t.blank {
        lines.push(format!("\t{{\"{m}\", 0, \"empty\", true}};"))
    }
    for (m, ch, tx) in t.globals.iter().filter(|g| !own(&g.0)) {
        lines.push(format!("\t{{\"{m}\", {ch}, \"{tx}\", true}};"))
    }
    lines.push(format!("}}\r\nname = \"{name}\"\r\n"));
    lines.join("\r\n")
}

fn encode(mut sheet: Sheet, tg: &Targets, inv: &Inventory, path: &Path) -> Result<()> {
    let p = sheet.rgb;
    if sheet.alpha.is_none()
        && sheet
            .materials
            .iter()
            .any(|m| inv.get(m).is_some_and(|v| v.blending == 2))
        && let Some(src) = tg
            .textures
            .iter()
            .find(|t| t.out == sheet.name)
            .and_then(|t| t.stock.as_ref())
    {
        let a = src.read()?;
        let img = image::GrayImage::from_fn(a.width, a.height, |x, y| {
            image::Luma([a.px[(y * a.width + x) as usize][3]])
        });
        sheet.alpha = Some(
            if (a.width, a.height) == (p.width, p.height) {
                img
            } else {
                image::imageops::resize(
                    &img,
                    p.width,
                    p.height,
                    image::imageops::FilterType::Triangle,
                )
            }
            .into_raw(),
        )
    }
    let mut out = io::BufWriter::new(fs::File::create_new(path)?);
    if let Some(alpha) = sheet.alpha {
        let px =
            p.px.into_iter()
                .zip(alpha)
                .map(|([r, g, b], a)| [r, g, b, a])
                .collect();
        dds::write(
            &Rgba {
                width: p.width,
                height: p.height,
                px,
            },
            &mut out,
        )?
    } else {
        dds::write(&p, &mut out)?
    }
    out.flush()?;
    Ok(())
}

pub fn stage(
    root: &Path,
    name: &str,
    units: &[String],
    tg: &Targets,
    inv: &Inventory,
    (sheets, layers): (Vec<Sheet>, Vec<Layer>),
    progress: &Progress,
) -> Result<PathBuf> {
    let first = units.first().ok_or("No DCS unit folder")?;
    let scratch = env::var_os("WT2DCS_STAGE")
        .map(PathBuf::from)
        .filter(|p| p.parent() == Some(root));
    let tmp = tempfile::Builder::new()
        .prefix("stage-")
        .tempdir_in(scratch.as_deref().unwrap_or(root))?;
    let dir = tmp.path().join(first);
    fs::create_dir(&dir)?;
    let rough = finish(tg, &layers, &dir)?;
    drop(layers);
    let lua = description(tg, &sheets, &rough, name);
    let n = sheets.len();
    for (i, s) in sheets.into_iter().enumerate() {
        progress.update(i, n);
        let file = format!("wt_{}.dds", s.name);
        if !convert::valid_name(&file) {
            return Err("Invalid DCS texture name".into());
        }
        encode(s, tg, inv, &dir.join(file))?
    }
    fs::write(dir.join("description.lua"), lua)?;
    for unit in units.iter().skip(1) {
        let d = tmp.path().join(unit);
        fs::create_dir(&d)?;
        for f in dir.read_dir()? {
            let f = f?;
            fs::copy(f.path(), d.join(f.file_name()))?;
        }
    }
    let liveries = root.join("liveries");
    for unit in units {
        let parent = liveries.join(unit);
        fs::create_dir_all(&parent)?;
        if !absolute(&parent)?.starts_with(root.canonicalize()?) {
            return Err("Unexpected link in staging directory".into());
        }
        let dst = parent.join(name);
        let old = tmp.path().join(format!("{unit}.old"));
        if dst.try_exists()? {
            if !dst.join("description.lua").is_file()
                || dst.read_dir()?.any(|f| {
                    f.is_err()
                        || f.is_ok_and(|f| {
                            let n = f.file_name();
                            let n = n.to_string_lossy();
                            !f.path().is_file()
                                || !(n == "description.lua"
                                    || n.starts_with("wt_") && n.ends_with(".dds"))
                        })
                })
            {
                return Err(format!(
                    "Choose another livery name. {} contains other files.",
                    dst.display()
                )
                .into());
            }
            fs::rename(&dst, &old)?;
        }
        if let Err(e) = fs::rename(tmp.path().join(unit), &dst) {
            if old.exists() && fs::rename(&old, &dst).is_err() {
                return Err(format!(
                    "Restore the previous livery from {}: {e}",
                    tmp.keep().display()
                )
                .into());
            }
            return Err(e.into());
        }
    }
    Ok(liveries.join(first).join(name))
}
#[test]
fn lua_order_and_line_endings() {
    let t = Targets {
        decal: vec!["z".into(), "a".into()],
        doff: vec!["a".into()],
        blank: vec!["b".into()],
        globals: vec![("g".into(), "NORMAL_MAP".into(), "m".into())],
        ..Default::default()
    };
    let s = Sheet {
        name: "base".into(),
        materials: vec!["part".into()],
        rgb: Rgb {
            width: 1,
            height: 1,
            px: vec![[0; 3]],
        },
        alpha: None,
    };
    let unavailable = Targets {
        textures: vec![dcs_read::Target {
            out: "base".into(),
            skin: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    let warning = description(&unavailable, std::slice::from_ref(&s), &[], "N");
    assert!(warning.contains("-- No readable stock for base."));
    assert_eq!(
        description(&t, &[s], &["base".into()], "N"),
        "livery = {\r\n\t{\"part\", 0, \"wt_base\", false};\r\n\t{\"part\", ROUGHNESS_METALLIC, \"wt_base_RoughMet\", false};\r\n\t{\"a\", 3, \"empty\", true};\r\n\t{\"z\", 3, \"empty\", true};\r\n\t{\"b\", 0, \"empty\", true};\r\n\t{\"g\", NORMAL_MAP, \"m\", true};\r\n}\r\nname = \"N\"\r\n"
    )
}
