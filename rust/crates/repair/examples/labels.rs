//! Run from the folder where fixtures.py labels wrote labels.json.
use repair::judge::*;
use serde::Deserialize;
use std::{env, fs::File, path::PathBuf};
#[derive(Deserialize)]
struct Input {
    before: f32,
    after: f32,
    size: f32,
    sure: bool,
    own: [f32; 4],
}
#[derive(Deserialize)]
struct Row(String, Input, Vec<f32>, f32, serde_json::Value);
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env::var("WT2DCS_REF")?).join("look3");
    let rows: Vec<Row> = serde_json::from_reader(File::open("labels.json")?)?;
    let forest = Forest::load()?;
    let mut errors = 0;
    let mut max = [0f32; 35];
    let mut dp = 0f32;
    for Row(name, q, f, p, y) in &rows {
        let img = image::open(root.join(name))?.into_rgb8();
        let n = img.height() as usize;
        let pic: [Vec<_>; 3] = std::array::from_fn(|j| {
            img.as_raw()
                .chunks_exact(n * 9)
                .flat_map(|row| {
                    bytemuck::cast_slice::<_, [u8; 3]>(&row[j * n * 3..(j + 1) * n * 3])
                        .iter()
                        .copied()
                })
                .collect()
        });
        let x = features(
            pic.each_ref().map(Vec::as_slice),
            &Proposal {
                before: q.before,
                after: q.after,
                sure: q.sure,
                size: q.size,
                own: q.own,
            },
        );
        for i in 0..35 {
            max[i] = max[i].max((f[i] - x[i]).abs())
        }
        let v = forest.chance(&x);
        dp = dp.max((p - v).abs());
        if accept(&x, v, false) != y.as_bool().unwrap_or(y.as_f64() == Some(1.)) {
            errors += 1;
            println!("{name} {v} vs {p}")
        }
    }
    println!(
        "{} pictures {errors} decisions differ, max chance {dp}, feature deltas {max:?}",
        rows.len()
    );
    assert_eq!(errors, 0);
    Ok(())
}
