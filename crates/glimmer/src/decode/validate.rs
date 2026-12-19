use super::*;
use gguf::GgmlType;

pub fn validate(m: &Model) -> Result<()> {
    if m.files.len() != 1
        || m.kv_str("general.architecture")? != "muse-glimmer"
        || m.kv_str("general.name")? != "Muse-Glimmer-1.5-30B"
        || m.kv_str("tokenizer.ggml.pre")? != "inkling2"
    {
        return Err("expected a single Muse-Glimmer-1.5-30B UD-Q4_K_XL GGUF".into());
    }
    for (key, n) in [
        ("block_count", 52),
        ("embedding_length", WIDTH),
        ("feed_forward_length", 19968),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 2),
        ("attention.sliding_window", 2048),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
    ] {
        let key = format!("muse-glimmer.{key}");
        if m.kv_u64(&key)? != n {
            return Err(format!("incompatible {key}").into());
        }
    }
    if m.kv_f64("muse-glimmer.rope.freq_base")? != 500000.
        || m.kv_f64("muse-glimmer.attention.layer_norm_rms_epsilon")? as f32 != 1e-5
        || m.kv_f64("muse-glimmer.logit_scale")? as f32 != 0.19611613
        || m.kv_f64("muse-glimmer.final_logit_softcapping")? != 20.
        || m.kv_u64("muse-glimmer.context_length")? < MAX_CTX as u64
    {
        return Err("incompatible Glimmer normalization, RoPE or context parameters".into());
    }
    let pattern = m
        .kv("muse-glimmer.attention.sliding_window_pattern")
        .and_then(|v| v.as_array())
        .ok_or("missing attention pattern")?;
    if pattern.len() != LAYERS
        || pattern
            .iter()
            .enumerate()
            .any(|(i, v)| v.as_bool() != Some(local(i)))
    {
        return Err("unexpected attention pattern".into());
    }
    let check = |name: &str, dims: &[u64]| -> Result<()> {
        let t = m.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        let ty = if dims.len() == 1 {
            GgmlType::F32
        } else {
            GgmlType::Q4_K
        };
        if t.dims != dims || t.ty != ty {
            return Err(format!("{name}: expected {ty:?} {dims:?}").into());
        }
        Ok(())
    };
    check("output.weight", &[WIDTH, VOCAB])?;
    check("token_embd.weight", &[WIDTH, VOCAB])?;
    check("output_norm.weight", &[WIDTH])?;
    for i in 0..LAYERS {
        for (name, k, n) in [
            ("attn_norm", WIDTH, 0),
            ("attn_q_norm", 128, 0),
            ("attn_k_norm", 128, 0),
            ("post_attention_norm", WIDTH, 0),
            ("ffn_norm", WIDTH, 0),
            ("post_ffw_norm", WIDTH, 0),
            ("attn_q", WIDTH, 4096),
            ("attn_k", WIDTH, 256),
            ("attn_v", WIDTH, 256),
            ("attn_gate", WIDTH, 4096),
            ("attn_output", 4096, WIDTH),
            ("ffn_gate", WIDTH, 19968),
            ("ffn_up", WIDTH, 19968),
            ("ffn_down", 19968, WIDTH),
        ] {
            let dims = [k, n];
            check(
                &format!("blk.{i}.{name}.weight"),
                &dims[..if n == 0 { 1 } else { 2 }],
            )?;
        }
    }
    if m.tensors().len() != 731 {
        return Err("unexpected tensor count".into());
    }
    Ok(())
}
