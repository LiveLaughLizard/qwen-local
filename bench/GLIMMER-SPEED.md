# Glimmer 1.5 generation on the RX 7900 XT

The production configuration uses llama.cpp Vulkan at b344b48, 131,072 context slots,
Q8_0 key and value caches, one request at a time, greedy sampling and low reasoning
effort. The main model is Unsloth UD-Q4_K_XL and the draft is DFlash2 Q4_K_M.
The comparison uses the same card, template and prompt set throughout.

With an idle `make serve-fast` server and Python 3 (available via `nix-shell -p python3`), run

```sh
python3 tools/glimmer-speed.py --repeat 2 --checks
```

This sends local requests and replaces cached history. Add `--long` for a synthetic
15K prefix. Each JSON line includes server timings, visible character count and
finish reason. The first case warms up the server. Each measured case generated
192 tokens except Rust, which generated 256. The rate counts generated tokens
including private reasoning. The combined rate divides the sum of generated tokens
after each first prediction by total decode seconds. It excludes prompt time.

## Results in tokens per second

| Configuration | Python | Prose | Rust | Repetitive edit | Combined |
|---|---:|---:|---:|---:|---:|
| 3 proposals | 103.9 | 66.8 | 67.7 | 111.3 | 81.4 |
| 5 proposals | 128.4 | 69.0 | 60.0 | 149.3 | 84.6 |
| 7 proposals | 141.8 | 70.8 | 60.2 | 183.6 | 88.8 |
| 7 proposals, confidence cutoff 0.25 | 136.6 | 66.2 | 59.4 | 179.9 | 85.9 |
| 8 proposals | 69.3 | 30.9 | 26.1 | 88.8 | 39.7 |
| Experimental Vulkan, 8 | 137.2 | 65.8 | 64.3 | 180.9 | 88.9 |
| Experimental Vulkan, 11 | 120.1 | 55.6 | 57.7 | 171.0 | 78.4 |
| Experimental Vulkan, 15 | 107.0 | 43.4 | 45.0 | 207.2 | 64.8 |
| UD-Q3_K_XL, 7 | 88.5 | 55.5 | 50.1 | 122.5 | 67.6 |

The stock seven-proposal and experimental 15-proposal rows each pool two runs.
Other rows are single runs. Two additional edit-only runs at 15 proposals measured
207.4 and 208.6 tok/s. Small differences in this sample are inconclusive. The
model may produce different continuations as batch size changes. These short
generation windows often end before a complete answer. In particular, one
baseline Rust run spent the entire output budget reasoning.

For the draft sweep, vary `--spec-draft-n-max` and `--spec-draft-p-min` in
a disposable copy of `tools/glimmer-fast.sh`. The cutoff stops the proposal
sequence when confidence drops after draft inference. It still runs the full
draft block. A proposal block also includes the current token. The stock Vulkan
backend uses its matrix-vector path for up to eight columns on this card.
For the experimental rows, a separate build changed only `mul_mat_vec_max_cols`
from 8 to 16 in `ggml/src/ggml-vulkan/ggml-vulkan-types.h`. The installed
server retains the stock backend.

## Interpretation

With seven proposals Glimmer accepted 99% of draft tokens on the repetitive
edit, 75% on Python, 28% on prose and 21–22% on Rust. Increasing the block size
helps when most proposals are accepted. On harder prompts the model discards
most of a larger block. Keep seven as the default for mixed use.

The native Rust engine's current four- and 16-token transformer passes measured
89.8 and 132.6 ms at a synthetic 15,540-token position. At perfect acceptance
that is at most 44.6 and 120.6 tok/s respectively before drafting, vocabulary
projection or sampling. A native port using these kernels would need a faster
verifier. The earlier llama.cpp seven-proposal Python check after a 15K padded
prefix reached 98.9 tok/s with 22.5 s spent processing the new input. Neither
test measures a full 128K conversation.

Even selecting the best row separately for each of the four tasks after seeing
the results gives 94.8 tok/s combined. This illustrates the limited benefit of
routing whole requests by task on this sample. It does not measure a policy that
changes the draft length inside a request.

Both main model quantizations and the experimental 11-proposal Q4 run passed
six small checks of program outputs. These checks catch obvious regressions.
They do not establish equivalent quality. Q3 saved roughly 2.3 GB in file size
but was slower on all four tasks, so the service keeps Q4.

After restoring the service, an independent run on port 8090 measured 86.2 tok/s
combined. The 15,531-token padded prompt took 22.93 seconds to ingest from cold
and generated 192 tokens at 98.2 tok/s.
