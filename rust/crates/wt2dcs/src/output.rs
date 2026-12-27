use super::*;
use crate::{painter, progress::Progress};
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
) -> Result<()> {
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
    let taken = repair::improve_with_stock(card, wt, &paints, dcs, &mut pics, load, |_| {})?;
    eprintln!("accepted {} repairs", taken.len());
    for r in taken {
        eprintln!("{} {r:?}", sheets[r.texture].name)
    }
    Ok(())
}

fn description(t: &Targets, sheets: &[Sheet], name: &str) -> String {
    let mut lines = vec![String::from("livery = {")];
    for s in sheets {
        let ch = if s.alpha.is_some() { 3 } else { 0 };
        for m in &s.materials {
            lines.push(format!("\t{{\"{m}\", {ch}, \"wt_{}\", false}};", s.name))
        }
    }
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
    for (m, ch, tx) in &t.globals {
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
    sheets: Vec<Sheet>,
    progress: &Progress,
) -> Result<PathBuf> {
    let first = units.first().ok_or("No DCS unit folder")?;
    let lua = description(tg, &sheets, name);
    let scratch = env::var_os("WT2DCS_STAGE")
        .map(PathBuf::from)
        .filter(|p| p.parent() == Some(root));
    let tmp = tempfile::Builder::new()
        .prefix("stage-")
        .tempdir_in(scratch.as_deref().unwrap_or(root))?;
    let dir = tmp.path().join(first);
    fs::create_dir(&dir)?;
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
    assert_eq!(
        description(&t, &[s], "N"),
        "livery = {\r\n\t{\"part\", 0, \"wt_base\", false};\r\n\t{\"a\", 3, \"empty\", true};\r\n\t{\"z\", 3, \"empty\", true};\r\n\t{\"b\", 0, \"empty\", true};\r\n\t{\"g\", NORMAL_MAP, \"m\", true};\r\n}\r\nname = \"N\"\r\n"
    )
}
