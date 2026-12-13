//! Recording an image through the encoder ([`VitGpu::encode`]) and its scratch layout.

use super::*;

impl VitGpu {
    /// Runs the encoder over `p` in `scratch` (at least [`VitGpu::scratch_bytes`]); returns the
    /// `[t / 4][2048]` embeddings.
    pub fn encode(&self, gpu: &Gpu, scratch: &Buffer, p: &Patches) -> Result<Vec<f32>> {
        let t = (p.px * p.py) as u32;
        let nm = t / 4;
        assert!(self.scratch_bytes(t) <= scratch.size, "scratch too small");
        let mut at = scratch.addr;
        let mut reg = std::collections::HashMap::new();
        for (name, b) in self.regions(t) {
            reg.insert(name, at);
            at += b.next_multiple_of(256);
        }
        let a = |n: &str| reg[n];
        let lo = |n: &str| if self.split { reg[n] } else { 0 };
        let so = |n: &str| reg[n] - scratch.addr;
        // inputs: columns, addend, positions; one host buffer in, the embeddings out
        let tt = t as usize;
        let in_bytes = (tt * KK as usize + tt * D) * 4 + tt * 8;
        let out_bytes = nm as usize * OUT * 4;
        let mut io = gpu.buffer(Heap::Host, (in_bytes.max(out_bytes)) as u64)?;
        {
            // SAFETY: a fresh buffer; plain f32 / u32 → bytes
            let b = unsafe { io.bytes_mut() };
            let f = |v: &[f32]| unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            };
            let (c, rest) = b.split_at_mut(tt * KK as usize * 4);
            c.copy_from_slice(f(&p.cols));
            let (ad, rest) = rest.split_at_mut(tt * D * 4);
            ad.copy_from_slice(f(&p.addend));
            for (i, q) in p.pos.iter().enumerate() {
                rest[8 * i..8 * i + 4].copy_from_slice(&q[0].to_le_bytes());
                rest[8 * i + 4..8 * i + 8].copy_from_slice(&q[1].to_le_bytes());
            }
        }
        let mut r = gpu.record(false)?;
        let h = &self.host;
        r.copy(h, self.params, scratch, so("params"), self.params_len);
        r.copy(&io, 0, scratch, so("hf"), tt as u64 * KK as u64 * 4);
        r.copy(
            &io,
            tt as u64 * KK as u64 * 4,
            scratch,
            so("q"),
            tt as u64 * D as u64 * 4,
        );
        r.copy(
            &io,
            (tt * (KK as usize + D) * 4) as u64,
            scratch,
            so("pos"),
            tt as u64 * 8,
        );
        r.copy(h, self.patch.off, scratch, so("stage"), self.patch.bytes());
        r.barrier();
        let pa = |o: u64| a("params") + o;
        let g = &self.gemm;
        let chunks = |n: u32| {
            (0..n)
                .step_by(CH as usize)
                .map(move |t0| (t0, CH.min(n - t0)))
        };
        // patch embedding: x = cols · Wpᵀ + (bias + position)
        g.record_pack(&mut r, a("hf"), KK, KK, t, a("ht"), lo("htl"));
        r.barrier();
        for (t0, n) in chunks(t) {
            g.record_mul(
                &mut r,
                a("stage"),
                D as u32,
                KK,
                a("ht") + t0 as u64 * KK as u64 * 2,
                lo("htl") + t0 as u64 * KK as u64 * 2,
                n,
                a("c"),
                D as u32,
            );
            r.barrier();
            self.post(
                &mut r,
                a("c"),
                a("q") + t0 as u64 * D as u64 * 4,
                D as u32,
                a("x") + t0 as u64 * D as u64 * 4,
                D as u32,
                D as u32,
                n,
                0,
            );
            r.barrier();
        }
        let d = D as u32;
        // debug: VIT_STOP=L returns the residual [t][1152] after L layers instead of the embeddings
        let stop: Option<usize> = std::env::var("VIT_STOP").ok().and_then(|v| v.parse().ok());
        let half = std::env::var("VIT_STOP_ATTN").is_ok_and(|v| v == "1");
        let nl = stop.unwrap_or(usize::MAX).min(self.layers.len());
        for (li, l) in self.layers.iter().enumerate().take(nl) {
            // the layer's matrices to the card (the products above are done: barrier)
            let mut so_m = [0u64; 4];
            let mut o = so("stage");
            for (i, m) in l.m.iter().enumerate() {
                r.copy(h, m.off, scratch, o, m.bytes());
                so_m[i] = scratch.addr + o;
                o += m.bytes().next_multiple_of(256);
            }
            self.ln(&mut r, a("x"), pa(l.ln1.0), pa(l.ln1.1), a("hf"), t);
            r.barrier();
            g.record_pack(&mut r, a("hf"), d, d, t, a("ht"), lo("htl"));
            r.barrier();
            for (t0, n) in chunks(t) {
                g.record_mul(
                    &mut r,
                    so_m[0],
                    3 * d,
                    d,
                    a("ht") + t0 as u64 * d as u64 * 2,
                    lo("htl") + t0 as u64 * d as u64 * 2,
                    n,
                    a("c"),
                    3 * d,
                );
                r.barrier();
                r.dispatch(
                    &self.qkv,
                    [HEADS as u32, n, 1],
                    &QkvArgs {
                        c: a("c"),
                        bias: pa(l.bqkv),
                        pos: a("pos") + t0 as u64 * 8,
                        q: a("q"),
                        k: a("kv"),
                        v: a("kv") + HEADS as u64 * t as u64 * DH as u64 * 4,
                        cs: 3 * d,
                        t0,
                        nt: t,
                        scale: 10000f32.powf(-2.0 / 36.0),
                    },
                );
                r.barrier();
            }
            r.dispatch(
                &self.attn,
                [t.div_ceil(64), HEADS as u32, 1],
                &AttnArgs {
                    q: a("q"),
                    k: a("kv"),
                    v: a("kv") + HEADS as u64 * t as u64 * DH as u64 * 4,
                    o: a("hf"),
                    nt: t,
                    os: d,
                    bf16: self.bf16 as u32,
                    pad: 0,
                },
            );
            r.barrier();
            g.record_pack(&mut r, a("hf"), d, d, t, a("ht"), lo("htl"));
            r.barrier();
            for (t0, n) in chunks(t) {
                g.record_mul(
                    &mut r,
                    so_m[1],
                    d,
                    d,
                    a("ht") + t0 as u64 * d as u64 * 2,
                    lo("htl") + t0 as u64 * d as u64 * 2,
                    n,
                    a("c"),
                    d,
                );
                r.barrier();
                self.post(
                    &mut r,
                    a("c"),
                    pa(l.bout),
                    d,
                    a("x") + t0 as u64 * d as u64 * 4,
                    d,
                    0,
                    n,
                    2,
                );
                r.barrier();
            }
            if half && li + 1 == nl {
                break;
            }
            self.ln(&mut r, a("x"), pa(l.ln2.0), pa(l.ln2.1), a("hf"), t);
            r.barrier();
            g.record_pack(&mut r, a("hf"), d, d, t, a("ht"), lo("htl"));
            r.barrier();
            for (t0, n) in chunks(t) {
                g.record_mul(
                    &mut r,
                    so_m[2],
                    FF as u32,
                    d,
                    a("ht") + t0 as u64 * d as u64 * 2,
                    lo("htl") + t0 as u64 * d as u64 * 2,
                    n,
                    a("c"),
                    FFP,
                );
                r.barrier();
                self.post(&mut r, a("c"), pa(l.bup), FFP, a("c"), FF as u32, 0, n, 1);
                r.barrier();
                g.record_pack(&mut r, a("c"), FFP, FF as u32, n, a("ut"), lo("utl"));
                r.barrier();
                g.record_mul(
                    &mut r,
                    so_m[3],
                    d,
                    FF as u32,
                    a("ut"),
                    lo("utl"),
                    n,
                    a("c"),
                    d,
                );
                r.barrier();
                self.post(
                    &mut r,
                    a("c"),
                    pa(l.bdown),
                    d,
                    a("x") + t0 as u64 * d as u64 * 4,
                    d,
                    0,
                    n,
                    2,
                );
                r.barrier();
            }
        }
        if stop.is_some() {
            let n = tt * D * 4;
            r.copy(scratch, so("x"), &io, 0, n as u64);
            r.barrier_host();
            let cmd = r.finish()?;
            gpu.run(&cmd)?;
            drop(cmd);
            let b = unsafe { io.bytes_mut() };
            let out = b[..n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            gpu.free(io);
            return Ok(out);
        }
        // merger: post LN, each 2 × 2 group (4 consecutive tokens) as one 4608 row, mm.0, GELU, mm.2
        self.ln(
            &mut r,
            a("x"),
            pa(self.post_ln.0),
            pa(self.post_ln.1),
            a("hf"),
            t,
        );
        let (m0, m2) = (self.mm[0].0, self.mm[1].0);
        let s2 = so("stage") + m0.bytes().next_multiple_of(256);
        r.copy(h, m0.off, scratch, so("stage"), m0.bytes());
        r.copy(h, m2.off, scratch, s2, m2.bytes());
        r.barrier();
        let mg = MERGED as u32;
        g.record_pack(&mut r, a("hf"), mg, mg, nm, a("ht"), lo("htl"));
        r.barrier();
        // the embeddings go to `q` (free now)
        for (t0, n) in chunks(nm) {
            g.record_mul(
                &mut r,
                a("stage"),
                mg,
                mg,
                a("ht") + t0 as u64 * mg as u64 * 2,
                lo("htl") + t0 as u64 * mg as u64 * 2,
                n,
                a("c"),
                mg,
            );
            r.barrier();
            self.post(&mut r, a("c"), pa(self.mm[0].1), mg, a("c"), mg, 0, n, 1);
            r.barrier();
            g.record_pack(&mut r, a("c"), mg, mg, n, a("ut"), lo("utl"));
            r.barrier();
            g.record_mul(
                &mut r,
                scratch.addr + s2,
                OUT as u32,
                mg,
                a("ut"),
                lo("utl"),
                n,
                a("c"),
                OUT as u32,
            );
            r.barrier();
            self.post(
                &mut r,
                a("c"),
                pa(self.mm[1].1),
                OUT as u32,
                a("q") + t0 as u64 * OUT as u64 * 4,
                OUT as u32,
                0,
                n,
                0,
            );
            r.barrier();
        }
        r.copy(scratch, so("q"), &io, 0, out_bytes as u64);
        r.barrier_host();
        let cmd = r.finish()?;
        gpu.run(&cmd)?;
        drop(cmd);
        let out = {
            // SAFETY: the GPU is done (run waits)
            let b = unsafe { io.bytes_mut() };
            b[..out_bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        gpu.free(io);
        Ok(out)
    }
}
