//! Writes the synthetic parity images of `data/vision` (raw RGB8): `gen_images OUT_DIR`.
fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("OUT_DIR"));
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 56) as u8
    };
    for (w, h) in [(1000usize, 700usize), (2000, 1500), (333, 517)] {
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // smooth gradients, a ring, and a little noise: structure that survives resizing
                let r = (x * 255 / w) as u8;
                let g = (y * 255 / h) as u8;
                let (dx, dy) = (x as f32 - w as f32 / 2.0, y as f32 - h as f32 / 2.0);
                let ring = (((dx * dx + dy * dy).sqrt() / 20.0).sin() * 120.0 + 128.0) as u8;
                let n = rnd() / 8;
                px.extend_from_slice(&[r.saturating_add(n), g.saturating_add(n), ring]);
            }
        }
        std::fs::write(dir.join(format!("grad-{w}x{h}.rgb")), px).unwrap();
    }
}
