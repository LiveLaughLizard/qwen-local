# Glimmer 1.5 generation on the RX 7900 XT

The initial comparison used llama.cpp Vulkan at b344b48, 131,072 context slots,
Q8_0 key and value caches, one request at a time, greedy sampling and low reasoning
effort. The main model is Unsloth UD-Q4_K_XL and the draft is DFlash2 Q4_K_M.
The comparison used the same card, template and prompt set throughout.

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
from 8 to 16 in `ggml/src/ggml-vulkan/ggml-vulkan-types.h`. The local
build retains the eight-column threshold.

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

## Prompt batches and verification cost

To compare cold prompts on a running fast server, use

```sh
python3 tools/glimmer-speed.py --padding 4096 --padding 8192 --checks
```

The filler counts exclude the question and chat template. Check that the server
reports zero cached tokens. The four-task combined decode score excludes both
padded prompts. Generation after the same question can vary slightly with batch
size and floating-point reduction order.

These measurements use the stock seven-proposal verifier. The main batch sets
both `-b` and `-ub`. The draft microbatch sets `--spec-draft-n-ubatch`.
Prompt times cover the server's prompt evaluation only.

| Main batch | Draft microbatch | 4,267 tokens | 8,363 tokens | Four-task decode tok/s |
|---:|---:|---:|---:|---:|
| 128 | 128 | 6.20 s | 12.06 s | 86.1 |
| 512 | 128 | 5.50 s | 10.67 s | 89.9 |
| 512 | 512 | untested | 10.63 s | 89.2 |
| 1,024 | 128 | untested | 10.23 s | 90.0 |

For the 128-token batch, a separate Vulkan build tested two rows per workgroup
instead of four for eight-column Q4_K × Q8_1 verification. That measured
87.1 tok/s combined. Increasing the workgroup from 32 to 128 threads gave
55.3 tok/s with four rows and 66.3 with two. These runs do not justify a custom
Vulkan library. Later tests below change loop unrolling.

With the 512/128 configuration, enabling `--backend-sampling` gave 92.2 tok/s
combined. These are individual runs, and the gain over 89.9 tok/s is small.
The larger prompt batch is the more consistent win. The 1,024/128 run used
about 0.6 GiB more total card memory than 128/128, including other applications
at the time of sampling. Keep enough headroom for the desktop.

The deployed 1,024/128 configuration with GPU sampling measured 91.8 tok/s
combined (150.0 Python, 71.0 prose, 63.2 Rust and 186.7 repetitive edit).
The cold 8,363-token prompt took 10.24 s and the cold 15,531-token prompt
took 19.10 s. They decoded at 100.9 and 99.8 tok/s respectively. All six
short checks passed. Streamed tool requests at temperatures 0 and 0.7 returned
the expected read call and JSON arguments. The second reused 659 of 664 tokens.

## Reusing edited prompts

Run `python3 tools/glimmer-reuse.py` on an idle server after restarting it. The test
replaces the cached conversation. It changes a city name deep in a synthetic
system message and checks the returned name at each step. The initial prompt
has 10,977 tokens. The first edit shortens it to 7,727 tokens and changes text
outside the original sliding window. Times below cover prompt evaluation.

| Checkpoint policy | Fresh | First edit | Tokens reused on edit | Replay | Extend | Second edit |
|---|---:|---:|---:|---:|---:|---:|
| Upstream | 13.31 s | 9.42 s | 0 | 0.08 s | 4.49 s | 1.56 s |
| Every two full batches | 13.77 s | 2.31 s | 6,143 | 0.08 s | 4.52 s | 1.52 s |
| Every full batch | 13.97 s | 1.05 s | 7,167 | 0.11 s | 5.30 s | 1.51 s |

The last run overlapped a CPU build. All 15 answers passed. The local build uses
two batches between periodic checkpoints to limit host RAM and retain more of
a long conversation. The server keeps at most 32 checkpoints, including ones
near user messages and the end of the prompt. Older prefixes can still be
evicted. A new run of the two-batch configuration used about 338 MiB more
anonymous resident memory after the five requests than at idle after startup.
This includes other allocations made during inference.

## Q4_K verification on the RX 7900 XT

The local Vulkan patch disables manual loop unrolling in the regular Q4_K
matrix-vector shader. It keeps the same quantization, iteration order and
reduction. Three consecutive runs of the four-task benchmark after each
server launch measured the following combined decode rates.

| Shader | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Upstream | 91.8 | 87.8 | 88.1 |
| Single iteration per loop | 97.3 | 92.2 | 92.5 |

The message hashes matched across shaders for each corresponding request,
including warmups. Responses varied between runs within each configuration.
The Rust case sometimes spent its entire token budget on reasoning. These
rates count those tokens too. The repetitive edit reached 196–200 tok/s
with the local patch.

After `make build-fast`, stop the server and run `bash tools/glimmer/test-q4k.sh`
on an idle card. This compiles the pinned llama.cpp operator harness and
compares Vulkan with the CPU reference at one through eight columns.
All 24 Q4_K cases passed, including both full-size eight-column feed-forward
products and partial workgroups with 129 rows.

A separate draft experiment used a 16-column verifier and switched from
seven proposals to 15 after three or six consecutive perfect rounds.
The combined rates were 92.4 and 89.9 tok/s. Always using 15 scored 63.7
combined and 234.5 on the edit. Reducing seven to three after two poor
rounds gave 90.0 combined. Fixed seven measured 94.8 before and after
this sweep. These are exploratory runs, some overlapping a CPU build.

## Visible latency and Mage effort

The pinned Glimmer template chooses strength 512 if its effort field is absent.
llama.cpp removes that field for `none` and `off`. This caused all four tasks
to reach their output limits before showing text on an unpatched run.
The local build defaults the embedded Glimmer template to strength 8 and
accepts `minimal` at strength 2. Explicit low, medium, high and xhigh render
8, 32, 256 and 512. Higher levels may help harder tasks.

```sh
python3 tools/glimmer/test-effort.py
python3 tools/glimmer-speed.py --stream --effort minimal --checks --python-checks
python3 tools/glimmer-speed.py --stream --effort minimal --repeat 2
python3 tools/glimmer-speed.py --stream --effort low --repeat 2
python3 tools/glimmer/test-tools.py --effort minimal --rows 1000
```

A pair of runs per setting measured **114.2 tok/s for minimal and 94.0 for low**
across four tasks. A separate minimal run reached 117.4 tok/s and passed all
18 checks. First visible text took 0.57 s on Python, 1.33 s on prose, 0.64 s
on Rust and 1.07 s on the edit. A null `first_visible_s` means no nonblank
answer text arrived before the limit. Output speed includes reasoning.
The checks cover short calculations and Python output, with limited evidence
about complex code quality. A system instruction at experimental strength 1
missed a sum of squares that strength 8 got right.

In the synthetic tool exchange with 1,000 index entries, minimal took 28.28 s
through the first complete tool call on a 21,691-token cold prompt. The two
answers after simulated file reads took 0.47 s and 0.33 s. Low took 28.70 s,
0.58 s and 0.40 s. The second tool result changed the answer in both runs.

## What would 200 tokens per second take?

Two minimal runs yielded 1,656 tokens after the first predictions, with
365 estimated verification rounds at 39.74 ms each. That gives 4.54 tokens
per round. At that yield, 200 tok/s needs 22.68 ms per round. At the measured
round time it needs 7.95 tokens per round, close to the maximum of eight.
Low delivered 3.73 tokens in 39.66 ms per round. The estimate subtracts
accepted proposals from decode steps. A clipped final block can bias it.

The target GGUF has 14.16 GB of transformer blocks and a 0.76 GB output head.
Reading them once at [AMD's nominal 800 GB/s](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html)
takes about 18.6 ms. This is a bandwidth estimate, assuming a complete read
from VRAM each round. It excludes draft inference, history and other work.

An offline experiment replayed actual accepted tokens and the following
target corrections against DFlash2's candidate scores. At each step it
expanded the most probable remaining prefix, keeping either 7 or 15 total
nodes across at most seven positions. The final column counts consecutive
positions where the correct token was anywhere in the candidate list.
Each count includes one target prediction. The last incomplete samples
were excluded. These are estimates on the original greedy round boundaries.
No branched verification was executed.

| Task at low effort | Rounds sampled | Greedy | 7 nodes | 15 nodes | Perfect candidate choice |
|---|---:|---:|---:|---:|---:|
| Python | 29 | 6.28 | 6.28 | 7.10 | 7.55 |
| Prose | 61 | 2.92 | 3.21 | 3.66 | 4.82 |
| Rust | 96 | 2.62 | 2.90 | 3.40 | 4.62 |
| Edit | 23 | 8.00 | 8.00 | 8.00 | 8.00 |

The unchanged sampler uses greedy drafting. Testing probabilistic drafting
with rejection sampling gave mixed results. At temperature 0.7 it scored
90.8 vs 83.6 tok/s for greedy drafting. At 1.0 it scored 81.7 vs 85.3.
Each comparison used one minimal run per setting with seed 42. These runs
sample different continuations. Use `--temperature` and `--seed` to vary
the request, and `--complete` to allow 2,048 tokens per measured answer.

The [official Meta pair](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
and the installed Unsloth pair rendered the same template and passed all
eight effort checks. At minimal, two runs per pair gave 99.9 tok/s for
Meta (4.28 tokens per round at 42.84 ms) and 118.6 tok/s for Unsloth
(4.66 tokens at 39.32 ms). One low run each gave 96.5 and 95.6 respectively.
The installed weights remain the default.

A longer minimal run with `--complete --stream` measured 115.1 tok/s over
38.82 seconds end to end. Python, prose and the repeated rename stopped
normally. Rust reached the 2,048-token limit. With `--padding 21500`, a
separate Python run evaluated 21,671 prompt tokens in 27.72 seconds and
decoded at 104.5 tok/s.

## Full-file edits

Run `python3 tools/glimmer-speed.py --stream --effort minimal --edits` to
check two sparse edits and three repeated renames. The first two files
have 56 data rows with one or four updates. The other three have 75 rows
and change a field name to one of three different lengths. The test
requires a normal stop and compares the entire response after stripping
outer whitespace. The edits are separate from the four-task average.

The local build tries llama.cpp's ngram-simple lookup before DFlash2.
The first comparison used a 16-token match and a cold prompt for each edit.
Glimmer verifies every proposed token before the server emits it.

| Maximum copied tokens | One change | Four changes | End-to-end seconds | Four-task tok/s |
|---|---:|---:|---:|---:|
| Disabled | 191 tok/s | 195 tok/s | 8.84 / 8.80 | 108.0 |
| 63 | 395 tok/s | 363 tok/s | 5.33 / 5.69 | 106.8 |
| 127 | 469 tok/s | 415 tok/s | 4.91 / 5.27 | 105.9 |

All six files matched. The two edits combined reached 440 tok/s at 127
tokens. The time to first visible text stayed around 2.4 seconds. A match
whose continuation differs from the desired answer can waste verification
work. In a longer suffix rename the 16-token matcher repeatedly copied the
wrong continuation and fell to 78 tok/s.

The launcher now requires 32 matching tokens. If an exact match is missing,
the patched lookup searches the last 8,192 tokens for evidence of a repeated
replacement in the latest 48 tokens. It tests up to 24 candidate alignments
and requires at least two applications of the same edit. It can propose up to
127 tokens, subject to normal model verification. Without a match it falls
back to the seven-token DFlash2 draft.

Run the CPU tests after `make build-fast` from the repo root inside `nix-shell`.

```sh
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -D_GLIBCXX_ASSERTIONS \
    -Itarget/glimmer-fast/bin/../../src/common tools/glimmer/test-edits.cpp \
    -o target/glimmer-fast/test-edits
target/glimmer-fast/test-edits
```

With the 32-token match and repeated-edit proposals, the five cold tests
at minimal effort measured 444.9 tok/s combined during generation and
24.45 seconds total including prompt processing. Each response stopped
normally and matched the expected file. These synthetic inputs contain
a lot of repetition.

| Change | Decode tok/s | Total seconds |
|---|---:|---:|
| One field in 56 rows | 446.5 | 4.99 |
| Four fields in 56 rows | 367.0 | 5.68 |
| Add a suffix to a name in 75 rows | 474.7 | 4.63 |
| Replace a name in 75 rows | 493.1 | 4.35 |
| Replace with a longer name in 75 rows | 471.1 | 4.80 |

### Getting back in sync after a change

A short edit used to require 32 new matching tokens before exact copying
could resume. When the repeated-edit check finds nothing, the new fallback
looks back at the latest 48 tokens. It requires at least six exact tokens
after the change and an exact match across all the text before it. Up to
six tokens on either side of the replacement may differ. It proposes the
original continuation for verification and never applies a speculative
change directly to the response.

Run the mixed tasks and both edit suites with the following command.

```sh
python3 tools/glimmer-speed.py --stream --effort minimal --edits --repo-edits
```

The repository suite sends three local source files to the loopback server.
It checks the response in memory and never writes or runs the generated code.
The comparison used the files at commit `8b6e8c6`. Subsequent changes to the
tests themselves change the input. The three renames were `codename` to
`project_name`, `successes` to `matches` and `suffix` to `tail_text`.

| Workload | Previous tok/s | With fallback tok/s | Previous wall time | With fallback wall time |
|---|---:|---:|---:|---:|
| Three repository edits | 245.0 | 262.2 | 13.92 s | 13.20 s |
| Five synthetic edits | 448.0 | 470.1 | 24.31 s | 23.57 s |

Each variant ran once and all 16 edited files passed. The four-task rate
was essentially unchanged at 115.4 and 116.0 tok/s. The three repository edits
have different lengths and spacing between changes than the synthetic
examples. All decode rates exclude prompt processing and include reasoning.

## ROCm comparison on the 7900 XT

An isolated build used NixOS ROCm 7.2.3, `GGML_HIP=ON` and
`CMAKE_HIP_ARCHITECTURES=gfx1100`. It passed the same 24 Q4_K matrix
comparisons against the CPU as the Vulkan build. Both used 131,072 context,
the installed model pair, seven DFlash2 proposals and minimal effort.
Each result combines two four-task runs and excludes padding and checks.

| Backend | Prompt batch | Sampler chain at temperature zero | Tokens per round | ms per round | Decode tok/s |
|---|---:|---|---:|---:|---:|
| Vulkan | 1,024 | Default | 4.81 | 41.39 | 116.3 |
| ROCm | 512 | Default | 4.56 | 46.13 | 98.9 |
| Vulkan | 1,024 | Temperature only | 4.63 | 43.12 | 107.3 |
| ROCm | 512 | Temperature only | 4.55 | 45.16 | 100.7 |

ROCm reported that the top-p sampler needed an unsupported GPU ARGSORT
operation. Restricting sampling to temperature removed the warning. Each
run also passed the six short checks. The 4,267-token prompt took 5.43 s
twice on Vulkan and 5.62 and 4.91 s on ROCm with the default sampler chain.

These are comparisons of working configurations. ROCm used a smaller
prompt batch to fit VRAM and was built before the isolated-edit fallback.
The mixed prompts can yield different continuations. The measured rates
favor keeping Vulkan for this workload.

## Larger assistant

The [Unsloth Q8_0 draft](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/main/dflash)
used about 1 GiB more space than the usual Q4_K_M draft. Both files were
tested intact. Even some full-precision tensors differed between the two
files, so this tests the available assistants as a whole.

For this comparison the target stayed at 131,072 tokens, batch and
microbatch were both 32, draft microbatch was 16, and speculation was
DFlash2 only with seven proposals. Both used the same main model,
Vulkan build, greedy sampling and minimal effort. These small batches
left about 1 GB free with Q8_0 loaded but slowed prompt processing.

| Assistant | Mixed decode tok/s | Tokens per round | ms per round |
|---|---:|---:|---:|
| Q4_K_M | 110.4 | 4.32 | 39.16 |
| Q8_0 | 106.7 | 4.37 | 40.96 |

Two runs per assistant and six short checks each. All checks passed.
The extra accepted tokens did not compensate for the slower rounds.

## Mage read → write

Mage's read tool formats each line with a six-character line number and a
tab. The write argument needs the original file contents. Those prefixes
regularly interrupted the 32-token match even when the contents were unchanged.

The patched server scans at most the last 16,384 prompt tokens once per
request for runs of at least three consecutively numbered lines. It tokenizes
a second copy without the prefixes. If normal lookup has no proposal, it
tries that copy before DFlash2. Each sequence gets a separate copy, cleared
on the next prompt. Glimmer receives the original prompt and verifies all
proposals. The server leaves the client's line numbers, files and tool
permissions alone.

Run the CPU test and the simulated agent test on the patched build.

```sh
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -D_GLIBCXX_ASSERTIONS \
    -Itarget/glimmer-fast/bin/../../src/common tools/glimmer/test-lines.cpp \
    -o target/glimmer-fast/test-lines
target/glimmer-fast/test-lines
python3 tools/glimmer/test-write.py --plain --edits
```

The Python test supplies a simulated read result for each of three test
files and asks Glimmer to call write with a renamed identifier. It checks
the destination and complete content in memory. The optional plain control
omits line numbers. No tool calls are executed.

| Input | Original tok/s | Patched tok/s | Original total | Patched total |
|---|---:|---:|---:|---:|
| Numbered | 177.2 | 282.9 | 21.84 s | 15.86 s |
| Plain | 283.0 | 279.1 | 13.93 s | 14.07 s |

These are single passes over the files at `6fe02d8`, alternating numbered
and plain inputs. The prototype checked all 12 destinations and contents
after stripping outer whitespace. The packaged test also checks outer
whitespace. The rates include reasoning and exclude prompt processing.
The wall times include both. Generating a whole file is particularly
favorable for this optimization. A short edit tool call may copy very
little text.

A second comparison used the packaged tests, including the updated
`test-tools.py` fixture. With `--edits`, the test also requests two
single-function edits. It matches the entire `old_string` and `new_string`
against the file and the expected rename. Both controls and patched runs
passed all numbered cases.

| Numbered input | Earlier tok/s | Packaged tok/s | Earlier total | Packaged total |
|---|---:|---:|---:|---:|
| Three writes | 165.6 | 287.6 | 23.32 s | 15.93 s |
| Two function edits | 169.7 | 268.0 | 14.85 s | 10.77 s |

The earlier build was serving while the next one compiled. These are short
samples with different system load. Prompt processing alone took 5.78 and
5.81 seconds for the writes and 4.08 and 3.99 for the edits, respectively.
The packaged build also passed all three unnumbered controls.

## Verifying a full Q8_1 activation block per lane

A separate Vulkan build assigned 32 weights to each lane in the Q4_K
matrix-vector product. Each lane computed all eight packed integer dot
products for one Q8_1 block and subtracted the full block offset once.
The default path splits that work between two lanes. Both kernels passed
the 24 CPU comparisons.

| Kernel | 19,968 × 6,656 | 6,656 × 19,968 | Mixed tok/s | ms per round |
|---|---:|---:|---:|---:|
| 16 weights per lane | 120.25 µs | 115.33 µs | 117.9 | 40.85 |
| 32 weights per lane | 103.14 µs | 92.36 µs | 120.0 | 40.50 |

The isolated measurements repeatedly multiply one matrix by eight
activation columns. Full generation traverses the entire model. Over
three mixed runs per build at minimal effort, the change in round time
was under 1%. Both builds passed the 18 short checks. The service keeps
the existing 16-weight calculation and reduction order.

## Switching between Mage conversations

With one slot, llama.cpp can reuse the active conversation or keep an
outgoing state in its existing host RAM cache. The upstream similarity
threshold of 0.10 often displaced a conversation without saving it when
two prompts shared most of their text. The fast launcher sets
`--slot-prompt-similarity 0.90` so that a larger change triggers the cache
path sooner. The cache limit stays unchanged. Cache entries can be evicted
and a server restart discards them.

Run `python3 tools/glimmer/test-switch.py` after a restart. It alternates
two 9,777-token synthetic conversations that share a long prefix and
checks the requested city each time. Times are end to end in seconds.

| Threshold | Initial | Alternate | Back | Again | Extend | Second return | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 12.56 | 5.10 | 5.05 | 5.05 | 1.06 | 5.16 | 33.97 |
| 0.90 | 12.57 | 5.16 | 0.61 | 0.57 | 2.20 | 0.69 | 21.80 |
| 0.90 live repeat | 12.52 | 5.14 | 0.61 | 0.58 | 2.19 | 0.68 | 21.73 |

All 18 city checks passed. Each return reused 9,772 tokens instead of
6,143. The extension after a restore reused 8,752 instead of 9,657, so
that individual request took longer. The independent single-conversation
test retained the same edit, replay and extension prefix lengths as before.
This change can use more system RAM for cached conversations and does
not improve cold prompt ingestion or decoding.

## Longer DFlash2 proposals after a confident block

Both variants used a separate 16-column Vulkan build with 32 weights
per lane. It passed 24 further Q4_K CPU checks at 9 through 16 columns.
For each block the draft selector computed the geometric mean of the
first seven maximum softmax probabilities at temperature 1. When the
mean fell below 0.86, the target verified at most seven proposals.

One variant attempted 15 proposals only after at least seven acceptances
and a prior confidence of at least 0.78. The other always computed 15
before deciding how many to verify. The normal prompt lookup stayed
enabled. Each variant ran the four tasks twice at minimal effort and
passed six exact-answer checks.

| Draft policy | Mixed tok/s | Tokens per round | ms per round |
|---|---:|---:|---:|
| Conditional expansion | 116.6 | 5.16 | 44.25 |
| Always compute 15 | 112.7 | 5.98 | 53.04 |

Neither variant beat the existing seven-token configuration consistently.
The longer blocks increased acceptance and the time spent on each round.

## What reaches the client

Use `--visible` to stream responses and count only visible text with the
local server's tokenizer. The benchmark stops the clock before sending the
text to `/tokenize`, with special tokens disabled. It does not include
reasoning or tool arguments in this count. Tokenizing the assembled text
can merge or split token boundaries. The denominator includes the initial
wait, prompt processing and all generation. The server's separate decode
counter includes reasoning and excludes prompt processing.

```sh
python3 tools/glimmer/test-speed.py
python3 tools/glimmer-speed.py --visible --complete 8192 --effort minimal
python3 tools/glimmer-speed.py --visible --complete 8192 --effort low
```

With no number, `--complete` keeps the earlier 2,048-token limit. Rust
reached that limit in both initial trials. In the runs below, all eight
answers stopped normally with the larger allowance. A normal stop checks
completion only. These generated answers were not executed or graded.

| Task | Minimal first text | Low first text | Minimal visible tok/s | Low visible tok/s |
|---|---:|---:|---:|---:|
| Python | 0.64 s | 0.64 s | 127.3 | 140.5 |
| Prose | 1.44 s | 1.84 s | 76.6 | 68.8 |
| Rust | 0.70 s | 4.48 s | 119.4 | 108.5 |
| Repetitive edit | 1.16 s | 1.17 s | 197.6 | 204.1 |

Minimal produced 3,820 visible tokens in 34.97 seconds, or 109.2 tok/s.
Low produced 4,669 in 46.42 seconds, or 100.6 tok/s. The corresponding
decode rates were 122.4 and 115.4 tok/s. Answer lengths differed, so
total time alone overstates the throughput difference.

### Preferring a longer cached tool exchange

Previously the server preferred a cached state only when it improved
both the number of matching tokens and the fraction of that state reused.
A short active request could win even when an earlier tool exchange
matched thousands more tokens. The local build also takes the longer
match when it saves at least 512 additional tokens. It retains the
upstream filters for adapters and for states with less than 25% reuse.
This changes the starting state for prompt evaluation. The server still
generates a fresh answer.

Run `python3 tools/glimmer/test-switch.py --short` to check the sequence
of a long prompt, a short prompt and a changed long prompt. The final
request reused 4,095 tokens instead of 651 and processed 2,382 instead
of 5,826. The times were 3.94 s and 8.47 s, respectively. The earlier
run overlapped a CPU build. The requested city changed on every call.
All six answers across both configurations matched.

A second test used the local Mage CLI in an isolated workspace with only
`read` and `list`, minimal effort and two steps. The prompt asked Mage
to read a copy of `tools/glimmer/test-tools.py` and return it with
`codename` renamed to `project_name`. The timing includes the read call
and the final answer. Visible tokens count only the text after the read
result. The 986-token file matched after trimming outer whitespace.
The raw text differed in outer whitespace.

| Live run | Prompt tokens processed after read | First file text | Total | Visible tok/s |
|---|---:|---:|---:|---:|
| Earlier warm run | 1,405 | 3.83 s | 6.27 s | 157.3 |
| New cold run | 1,405 | 5.93 s | 8.43 s | 117.0 |
| New warm run 1 | 5 | 2.89 s | 5.39 s | 182.8 |
| New warm run 2 | 5 | 2.47 s | 4.97 s | 198.5 |

The warm requests repeated the same instructions and file. The result
does not estimate performance on a new project or free-form generation.

As a stale-cache check, the temporary sample used three successive values
for the project name. All three returned files matched the current contents
after the rename and outer-whitespace trimming. The post-read request
processed 1,025 tokens in each case. End-to-end visible rates were 139.8,
141.3 and 165.0 tok/s. The original repository file stayed unchanged.

## DFlash2 at 256K

The XT allocated 262,144 slots with the full seven-token assistant and
127-token lookup. The global Q8_0 cache grew from 884 to 1,768 MiB.
The assistant uses sliding attention. Its KV allocation stayed at 23.91 MiB.
The desktop and server together left 745 MiB free at the end of the
256K test. Other desktop workloads can reduce this margin.

| Context | Prompt batch | Draft microbatch | 4,267 prompt tokens | Four-task decode |
|---|---:|---:|---:|---:|
| 131,072 | 512 | 32 | 5.78 s | 114.5 tok/s |
| 131,072 | 128 | 32 | 6.58 s | 110.7 tok/s |
| 262,144 | 128 | 32 | 6.55 s | 110.9 tok/s |

Each row is a single short run. The last row is available as
`make serve-fast-256k`. Use `python3 tools/glimmer-speed.py --visible --effort minimal --padding 4096 --checks`
to repeat the workload. All six checks passed at 256K. These runs don't
measure speed or retrieval accuracy with a full context.

## Four-bit verifier throughput

Using the pinned Vulkan operator harness on the XT, I timed repeated
matrix products on synthetic weights with eight activation columns.
The dimensions match Glimmer's feed-forward layers. Each timing is
microseconds per operation, with a smaller number indicating less time.

| Format | 19,968 × 6,656 | 6,656 × 19,968 |
|---|---:|---:|
| Q4_K (installed) | 119.95 | 114.49 |
| Q4_0 | 143.43 | 140.29 |
| Q4_1 | 147.36 | 145.06 |
| IQ4_NL | 192.82 | 190.39 |

To reproduce, restrict `make_test_cases_perf()` in the exported
`tests/test-backend-ops.cpp` to the two full-sized cases from
`tools/glimmer/test-q4k.sh` for each listed weight type and run
the harness with `perf -b Vulkan0 -o MUL_MAT`. These are isolated
timings. They don't evaluate model quality or predict end-to-end
throughput. The server continues to use the original GGUF.

At 4.55 generated tokens per round, 200 tok/s requires 22.75 ms.
One 14.92 GB read takes about 18.65 ms at peak bandwidth, leaving
4.1 ms for everything else. A separate instrumented run at eight
columns spent about 6 ms in the draft graph alone. Timings vary
with profiling overhead, but improving verification alone would
leave very little margin. More accepted tokens per round are
especially important for fresh prose and code.

## Fresh answers and source reuse

Breaking out the complete minimal-effort run above gives a clearer
picture of new answers. The following includes each response through
its stop token. Each group uses total tokens divided by total time.

| Tasks | Generated tok/s during decode | Visible tok/s end to end |
|---|---:|---:|
| Python and Rust | 129.4 | 120.9 |
| Prose | 86.8 | 76.6 |
| All three fresh answers | 112.9 | 103.8 |
| Repeated edit | 404.0 | 197.5 |

Python averaged 5.97 tokens per verification round and Rust 5.44.
At the same acceptance, reaching 200 generated tok/s would require
29.8 ms and 27.2 ms respectively. Prose averaged 3.50 tokens per
round and would need 17.5 ms, below the time to read the weights
once at nominal peak bandwidth. These estimates apply to the given
answers, with the same round boundaries and draft policy.

## Exploiting repeated Q4_K scales

A full scan of the installed GGUFs found 108,802,304 Q4_K blocks in
the target and 9,984,000 in the assistant. Each 256-weight block has
eight identical six-bit scale values and eight identical six-bit minimum
multipliers. The values vary from block to block. This is consistent
with the [model card's group size of 256](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

An isolated shader used the first pair for all eight subgroups of each
regular Q4_K matrix-vector product. The test harness replicated one
pair across all eight subgroups before both CPU and GPU evaluation.
All 24 cases passed. Both builds passed 18 answer checks and averaged
4.63 tokens per round over two short minimal runs each.

| Shader | ms per round | Mixed tok/s |
|---|---:|---:|
| Standard | 41.16 | 112.4 |
| First pair only | 40.65 | 113.8 |

This shortcut would compute incorrect products on arbitrary Q4_K
weights. The small observed difference does not justify a separate
launcher and validation step. The server keeps the general shader.

## Proposing a renamed file

When the prompt before a numbered file mentions a change like
`old_name to new_name`, the server constructs a second candidate
by replacing repeated whole identifiers. If lookup in the original
file fails, a 12-token suffix match can start a proposal from that
candidate. The target still sees the unmodified prompt. Candidates
are cleared at the start of each request.

| Numbered file task | Earlier lookup | With rename candidate | Earlier total | New total |
|---|---:|---:|---:|---:|
| Three simulated writes | 283.1 tok/s | 330.6 tok/s | 15.92 s | 14.53 s |
| Two function edits | 266.5 tok/s | 291.0 tok/s | 10.79 s | 10.24 s |

The rates count generated tokens during decode. Total times include
prompts. All five calls matched their expected arguments. Two further
checks preserved the original file exactly, including when a proposed
rename was canceled. Run `python3 tools/glimmer/test-write.py --edits --unchanged`
to check all seven cases. A shorter 10-token trigger on the original
file alone measured 285.6 and 279.3 tok/s and was discarded.

In a separate isolated Mage CLI session with read and list enabled,
the assistant read a copy of `tools/glimmer/test-tools.py` and returned
the file with `codename` renamed to `project_name`. The 986 visible
answer tokens took 8.21 s cold and 5.19 s on repeat, including both
model requests and the read. This gives 120.1 and 190.1 visible tok/s.
The CLI answer matched after trimming outer whitespace. Both warm
requests evaluated five prompt tokens each. The second warm request
spent 4.28 s decoding, including reasoning.

## Repeating a Mage read with all 17 tools

A long shared tool schema kept about 53% of the previous state when
Mage repeated the request that initiated a read. The original 50%
retention rule discarded the rest. The local scheduler now also saves
the longer entry in the existing RAM cache when the next request is
at least 1,024 tokens shorter. This can increase RAM traffic and evict
other conversations sooner. No cache is persisted across restarts.

For a synthetic check use `python3 tools/glimmer/test-switch.py --rewind`.
The long, short and returning prompts require three different answers.
With a fresh history the return processed 1,528 tokens before the change
and 1,025 afterward. A later control with matching history already saved
processed only 122. Results depend on checkpoint positions and prior
conversations. All three city answers were correct in each trial.

I ran the Mage CLI in an isolated workspace with 17 tool definitions,
minimal effort and a local proxy that buffered each response and permitted
only a single read of the fixture. The proxy reconstructed the tool call
with a fixed ID and passed the answer text to Mage. These are wall times
for the two requests together. The 986-token returned file matched after
trimming outer whitespace.

| Requested replacement | New prompt tokens after read | Visible tok/s on repeat |
|---|---:|---:|
| project_name, previous scheduler | 1,399 | 145.8 |
| project_name, first repeat after rebuild | 1,399 | 150.5 |
| project_name, later returns | 5 | 196.3, 206.3, 194.7 |
| project_label, separate request | 5 | 172.7, 161.6 |

One warm test with a brief instruction to avoid progress updates went
from 149.5 to 202.0 visible tok/s as replay fell from 1,373 to five
tokens. That instruction alone had little effect with the original
scheduler. The user’s Mage profile is unchanged. These timings apply
to a repeat read and rename. Fresh requests have no matching file
history to restore.

## Complete responses with larger verification blocks

[Meta’s deployment measurements](https://research.meta.ai/blog/muse-glimmer-1-5)
use 16-token verification on the MI300X. I repeated the complete-answer
test on the XT with the local eight-column shader and an experimental
16-column build using 32 weights per lane. The latter passed the 24
CPU comparisons for 9–16 columns. Both runs used the same prompting,
minimal effort, greedy sampling, Q8_0 KV, 128K context, prompt lookup,
and an 8,192 token output limit. All four answers stopped normally and
all six short checks passed on each build. Response lengths differed.

| Workload | 8 generated tok/s | 16 generated tok/s | 8 visible tok/s | 16 visible tok/s |
|---|---:|---:|---:|---:|
| Python | 155.1 | 143.9 | 132.1 | 123.6 |
| Rust | 125.6 | 126.9 | 120.5 | 121.0 |
| Prose | 79.4 | 55.7 | 70.0 | 49.0 |
| Repeated edit | 406.5 | 464.4 | 198.3 | 212.9 |
| Fresh Python and Rust | 131.0 | 130.5 | 122.8 | 121.6 |
| All three fresh answers | 110.6 | 94.5 | 102.1 | 87.0 |
| All four | 119.8 | 104.2 | 107.4 | 93.3 |

On the two fresh coding tasks, the wider build yielded 8.18 tokens
per round at 62.72 ms. The standard build yielded 5.68 at 43.36 ms.
The wider build would need about 40.9 ms per round to reach 200 tok/s
at its measured acceptance. Its extra work outweighed the gain across
the full mix. The default stays at seven proposals plus one target token.

### Native 16-column integer matrix test

The Vulkan driver on the XT reported support for 16 × 16 × 16 signed
integer cooperative matrices. I tested a 16-column tile in the pinned
Q4_K by Q8_1 matrix kernel. Its existing smallest workgroup tile spans
32 columns. Each experimental tile used one 32-lane wave per 32 rows,
a 16-column wave tile and the normal kernel for widths above 16.
All three variants passed 24 CPU comparisons each at widths 9 through
16, including the full feed-forward shapes at 16.

| Width 16, time per product | 19,968 × 6,656 | 6,656 × 19,968 |
|---|---:|---:|
| Standard matrix kernel | 384.00 µs | 367.03 µs |
| 32 × 16 tile | 316.14 µs | 308.69 µs |
| 64 × 16 tile | 307.90 µs | 306.24 µs |
| 128 × 16 tile | 302.39 µs | 296.81 µs |
| Experimental 16-column vector kernel | 179.14 µs | 166.39 µs |

Even the best matrix tile took substantially longer than the vector
kernel used in the complete 16-token trial. The live build keeps
the original dispatch policy.
