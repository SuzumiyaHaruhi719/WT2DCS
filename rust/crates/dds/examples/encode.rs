use std::{fs::File, io::Read, time::Instant};
fn run<const N: usize>(width: u32, height: u32) -> std::io::Result<()> {
    let mut pic = soup::Picture {
        width,
        height,
        px: vec![[0; N]; width as usize * height as usize],
    };
    File::open("pic.raw")?.read_exact(pic.px.as_flattened_mut())?;
    let now = Instant::now();
    dds::write(&pic, File::create("pic.dds")?).map_err(std::io::Error::other)?;
    println!("{:?}", now.elapsed());
    Ok(())
}
fn main() -> std::io::Result<()> {
    let a = std::env::args()
        .skip(1)
        .map(|s| s.parse::<u32>().expect("width height channels"))
        .collect::<Vec<_>>();
    match a.as_slice() {
        [w, h, 3] => run::<3>(*w, *h),
        [w, h, 4] => run::<4>(*w, *h),
        _ => panic!("usage: encode width height channels (reads pic.raw, writes pic.dds)"),
    }
}
