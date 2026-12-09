//! TODO V3: the grid decoders on the GSQ-RCO IQ3_XXS file (skipped without it). Prints, per routed-expert
//! tensor, the type and RMS of expert 0 so a broken layout (garbage scales) stands out against its
//! neighbours of other types; asserts finite values and a plausible RMS.
use std::path::PathBuf;

#[test]
fn expert_rms_by_type() {
    let p = std::env::var("AMD_ENGINE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_default();
    let Ok(m) = gguf::Model::open(&p) else { return };
    for t in m.tensors().iter().filter(|t| t.name.contains("_exps")) {
        let rows = t.dims[1];
        let y = quant::dequantize_rows(&m, t, 0, rows);
        assert!(y.iter().all(|v| v.is_finite()), "{}", t.name);
        let rms = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        println!("{:32} {:8} rms {rms:.5}", t.name, t.ty.to_string());
        assert!((1e-4..1.0).contains(&rms), "{} rms {rms}", t.name);
    }
}
