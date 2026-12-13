//! Decodes an image file the way the server does and writes raw RGB8: `to_rgb IN OUT.rgb` (prints W H).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let img = vision::preprocess::decode(&std::fs::read(&a[1]).unwrap()).unwrap();
    std::fs::write(&a[2], &img.px).unwrap();
    println!("{} {}", img.w, img.h);
}
