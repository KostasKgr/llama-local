# Qwen4 35B-A3B UD-IQ4_XS Windows baseline

Measured December 4, 2026 on an OMEN MAX 16 with a Core Ultra 9 275HX, RTX 5090
Laptop GPU (24 GB VRAM), and 32 GB installed RAM. The two T3 threads decoded at
114–116 tokens/s overall and about 107 tokens/s in the 64–96K prompt bucket,
with actual prompts up to 79,852 tokens. Windows available RAM fell to 120 MiB
in the second run. A separate direct API request processed 125,067 prompt
tokens with an image and decoded at 93.5 tokens/s.

## Configuration

| Setting | Value |
| --- | --- |
| Profile and runtime | [qwen4](../../profiles/qwen4.json), Windows-native llama.cpp b12973, CUDA 13.5 |
| Model and projector | Unsloth Qwen4-35B-A3B `UD-IQ4_XS` and BF16 projector |
| Context and slots | 131,072 tokens, one slot, unified KV disabled |
| Batch / microbatch | 1024 / 256 |
| Target and MTP KV formats | `q8_0` for K and V in both |
| Expert placement | 100% of routed expert weights assigned to CUDA across the 40 main layers |
| Other placement | CPU vision projector and memory-mapped host n-gram lookup table |
| Prompt cache and checkpoints | 10,240 MiB prompt-cache limit, 20 retained checkpoints per slot maximum |
| Speculative decoding | Embedded MTP, depth 2 |
| Reasoning and client output | `high`, preserved reasoning, 16,384-token client output allowance |
| Sampling | Temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0 |

Both server logs record full CUDA layer placement. The expert percentage
describes configured placement. Windows GPU and memory counters below are
sampled separately. The artifact pins are in
[models.json](../../manifests/models.json) and
[runtimes.json](../../manifests/runtimes.json).

## T3 agentic runs

Two fresh T3 threads ran the same read-only P2 code investigation with Pi at
`high` against fixture commit `32ecd71726fee16f335484c1f95cbce126d461f6`. The
prompt differed only in its nonce file. The runs were sequential, each on a
fresh Qwen4 Windows process through an isolated loopback port. Windows reported
the Balanced power scheme. T3 wall time excludes model load and the one-token
warm-up. Prefill counts only newly evaluated tokens. Whole-window throughput
uses the interval from the first request start to the last request finish.

- [Qwen4 35B high thinking · T3 benchmark 1](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:59dbb62af7428752027ddec8cc243cf78f5d02b778ea0f86addbce35357eb2f4)
- [Qwen4 35B high thinking · T3 benchmark 2](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:aa1783a19dab67cdaa3f8bc67b269c052122edaad52d0b2907779f1468db2de2)

| Measurement | Thread 1 | Thread 2 |
| --- | ---: | ---: |
| Required files read / nonce verified | 5 of 5 / yes | 5 of 5 / yes |
| T3 wall time | 81.2 s | 102.2 s |
| Completed API requests / tool calls / tool errors | 14 / 28 / 0 | 20 / 32 / 2 |
| Largest prompt | 79,107 tokens | 79,852 tokens |
| Newly evaluated prompt / generated tokens | 76,354 / 5,260 | 75,942 / 7,348 |
| First prefill | 9,086 tokens in 4.66 s | 9,083 tokens in 4.77 s |
| Total prefill / decode time | 34.7 / 45.4 s | 35.2 / 64.3 s |
| Prefill / decode throughput | 2,202.5 / 115.9 tok/s | 2,155.2 / 114.2 tok/s |
| Whole-window output throughput | 64.8 tok/s | 71.8 tok/s |
| MTP accepted / drafted | 2,873 / 4,748 (60.5%) | 4,023 / 6,612 (60.8%) |
| Checkpoints created / restored / max retained | 29 / 3 / 19 | 41 / 2 / 19 |
| Later full re-prefills | 0 | 0 |
| Routed expert weights assigned to VRAM | 100% | 100% |
| Peak whole-GPU VRAM used | 23,518 MiB | 23,518 MiB |
| Peak server working set | 20,706 MiB | 21,130 MiB |
| Peak RAM prompt-cache occupancy | 205 MiB | 205 MiB |
| Minimum available Windows RAM | 283 MiB | 120 MiB |
| Busy GPU power, median / peak | 142.3 / 173.5 W | 141.8 / 173.3 W |
| Busy GPU temperature, median / peak | 63 / 64 °C | 63 / 65 °C |
| CPU package power, median / peak | 32.8 / 88.5 W | 38.8 / 91.0 W |

| Full prompt context | Thread 1 later prefill | Thread 2 later prefill | Thread 1 decode | Thread 2 decode |
| --- | ---: | ---: | ---: | ---: |
| <32K | 2,301 tok/s | 2,264 tok/s | 151.3 tok/s | 143.6 tok/s |
| 32–64K | 2,323 tok/s | 2,307 tok/s | 131.1 tok/s | 128.9 tok/s |
| 64–96K | 2,055 tok/s | 1,927 tok/s | 107.1 tok/s | 106.6 tok/s |

Later-turn rates exclude the first request. The 64–96K bucket contained 7 and
11 requests respectively, and both threads stayed below 80,000 prompt tokens.
Busy GPU samples use a 50% utilization threshold. Available RAM is system-wide.
The 10 GiB limit applies to cached prompts and the server working set includes
other allocations. Thread 2 generated 40% more tokens and recovered from two
shell actions denied by the read-only policy. The file and nonce audit
establishes that the benchmark task was exercised. The timings are two
observations with different generated histories.

## Direct API smoke tests

All four cases used the same high-thinking profile. The short smoke checked
arithmetic and two 128×128 images. The separate long request combined a green
image with arithmetic near the context limit. It returned the correct color
and arithmetic answer with about 690 MiB of free whole-GPU VRAM sampled at the
end of the request.

| Case | Prompt / reused tokens | Generated tokens | Prefill | Decode | MTP accepted / drafted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 43 / 0 | 73 | 34.8 tok/s | 110.5 tok/s | 41 / 62 |
| Red image | 53 / 13 | 34 | 89.3 tok/s | 124.5 tok/s | 19 / 28 |
| Blue image | 53 / 13 | 46 | 136.3 tok/s | 133.6 tok/s | 25 / 40 |
| Near-128K image and arithmetic | 125,067 / 0 | 466 | 1,993.9 tok/s | 93.5 tok/s | 265 / 400 |

## Local evidence

The raw files live in the ignored `logs/qwen4/` tree on the benchmark machine.
Each T3 directory contains `measurements.json`, `requests.json`, the PI tool
audit inputs, and GPU and host samples.

- Thread 1: `agentic-20261204T173642Z-t3-qwen4-p2-1/`
- Thread 2: `agentic-20261204T173925Z-t3-qwen4-p2-2/`
- API smoke: `smoke-20261204-192922/result.json`
- Near-128K vision check: `long-smoke-20261204-193010/result.json`

The test-owned servers were stopped after measurement. The fixture remained
clean and its PI policy and the temporary test model registration were restored.
