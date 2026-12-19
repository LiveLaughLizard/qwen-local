//! Treat Glimmer's dense projection as a single expert shared by every
//! token in the batch. The existing Q4_K WMMA kernel expands each block
//! into shared memory once for up to 128 columns, accumulating in FP32.
use super::*;
use engine::weights::DeviceTensor;
use gpu::Recorder;

pub const MAX_BATCH: usize = 128;
pub const BATCHES: [usize; 3] = [128, 32, 16];
// Bound attention scratch irrespective of the configured context. The
// split-major layout needs one 130-float record per (split, column, head).
const PARTS: usize = 2048;
pub const PART_BYTES: u64 = (PARTS * 32 * 130 * 4) as u64;

pub fn tiles(batch: usize) -> usize {
    (PARTS / batch).min(128)
}

pub fn fits(batch: usize, end: usize) -> bool {
    end <= 4096 * tiles(batch)
}

pub fn batch_for(pos: usize, remaining: usize) -> usize {
    BATCHES
        .into_iter()
        .chain([BATCH])
        .find(|&n| remaining > n && fits(n, pos + n))
        .unwrap_or(1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pack {
    src: u64,
    dst: u64,
    stride: u32,
    n: u32,
    padded: u32,
    groups: u32,
    low: u64,
}
unsafe impl Args for Pack {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Multiply {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64,
}
unsafe impl Args for Multiply {}

pub struct Dense {
    pack: Kernel,
    multiply: Kernel,
    items: Buffer,
    packed: u64,
}

impl Dense {
    pub fn new(gpu: &Gpu, arena: &mut gpu::Arena) -> gpu::Result<Self> {
        let packed = arena
            .alloc(engine::gemm::x_bytes(MAX_BATCH as u32, 19968))?
            .addr;
        let mut items = gpu.buffer(Heap::Host, 16 * BATCHES.len() as u64)?;
        // Static descriptors: expert 0, first column 0, column count, padding.
        // The coherent mapping is initialized before any GPU submission.
        let bytes = unsafe { items.bytes_mut() };
        bytes.fill(0);
        for (i, n) in BATCHES.iter().enumerate() {
            bytes[i * 16 + 8..i * 16 + 12].copy_from_slice(&(*n as u32).to_ne_bytes());
        }
        Ok(Self {
            pack: gpu.kernel("glimmer_pack", kernels::PACK16, 32, &[])?,
            multiply: gpu.kernel("glimmer_dense", kernels::GEMM_EXP_Q4_K, 32, &[0])?,
            items,
            packed,
        })
    }

    pub fn record(&self, r: &mut Recorder, t: &DeviceTensor, n: u32, src: u64, dst: u64) {
        let k = t.dims[0] as u32;
        let rows = t.dims[1] as u32;
        let padded = engine::gemm::pad(n);
        let index = BATCHES.iter().position(|&b| b == n as usize).unwrap();
        r.dispatch(
            &self.pack,
            [(padded * (k / 16)).div_ceil(256), 1, 1],
            &Pack {
                src,
                dst: self.packed,
                stride: k,
                n,
                padded,
                groups: k / 16,
                low: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.multiply,
            [1, rows / 64, 1],
            &Multiply {
                w: t.addr,
                w_stride: 0,
                items: self.items.addr + 16 * index as u64,
                b: self.packed,
                c: dst,
                row_bytes: k / 256 * 144,
                k,
                c_stride: rows,
                pad: 0,
                b_lo: 0,
            },
        );
        // The next projection reuses the packed activation buffer.
        r.barrier();
    }
    pub fn free(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.pack);
        gpu.destroy_kernel(self.multiply);
        gpu.free(self.items);
    }
}

#[test]
fn schedule() {
    for (pos, n) in [
        (0, 128),
        (65536, 32),
        (262144, 16),
        (524271, 16),
        (524283, 4),
        (524286, 1),
    ] {
        assert_eq!(batch_for(pos, 524288 - pos), n);
    }
    for n in BATCHES {
        assert!(n <= REWIND);
        assert!(fits(n, tiles(n) * 4096));
        assert!(!fits(n, tiles(n) * 4096 + 1));
        assert!(n * tiles(n) <= PARTS);
    }
    assert_eq!(batch_for(0, 128), 32);
}
