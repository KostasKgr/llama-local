# Qwen4 35B-A3B Windows baseline with updated MTP, 2026-12-08

MTP acceptance rose to **71.6%**, up 10.8–11.1 percentage points from the two
[December 4 baseline runs](WINDOWS_BASELINE.md). Decode was **106.1 tok/s**
overall, down 7.1–8.4%. Decode improved below 64K and fell to 98.0 tok/s in the
64–96K band, where the December 8 thread generated 78.5% of its tokens versus
68.1–69.6% on December 4. MTP acceptance in that band rose from 57.9–58.7% to
66.9%.

This is the baseline for the December 7 MTP deployment. The single new run had
more API requests, higher sampled CPU package power, and a different generated
history. The throughput changes describe the observed runs under those conditions.

## Deployment and workload

- Unsloth `UD-IQ4_XS` shard 1 moved from `85a5118` to `9bf1758`, with SHA-256
  `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`.
  The update was limited to the embedded MTP weights in that shard.
  [Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/9bf175881f7277a5721b020e78d42b0983b07cb1) ·
  [Model manifest](../../manifests/models.json)
- Both dates used the Windows-native llama.cpp `b12973` CUDA 13.5 profile on the
  RTX 5090 Laptop GPU with Windows Balanced power. The profile used one 131,072-token
  slot, batch 1,024 and microbatch 256, `q8_0` K/V for the target and draft, a
  10 GiB RAM prompt cache, up to 20 checkpoints, and embedded MTP with a
  two-token draft maximum. The BF16 vision projector used the CPU. [Profile](../../profiles/qwen4.json)
- Pi ran at `high` with the same read-only P2 prompt and fixture commit
  `32ecd71726fee16f335484c1f95cbce126d461f6`, with a fresh nonce and a fresh server
  on port 41832. A one-token warm-up preceded collection. The audit verified all
  five required files and the nonce. The read-only policy blocked two shell
  redirections. The fixture and Pi configuration were restored after the run.
- `task agent:verify` passed all 124 tests and `python3 llama.py verify qwen4`
  verified all pinned artifact hashes. The local upgrade applied Unsloth’s graft
  script to a staged copy. It fetched 594 MB of MTP data and used WSL storage for
  temporary files after the Windows mount rejected truncation of the script’s
  anonymous temporary file. The cutover kept a copy of the previous shard for rollback.
  [Unsloth graft instructions](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md)

## Agentic comparison

[Qwen4 · December 7 MTP agentic benchmark](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:3abe653b7dd089b920b93616f9ef67d313f1adf70086201fe1ba38f8f6e42822)

Prefill throughput counts newly evaluated tokens. Whole-window throughput spans
from the first request start to the last request finish. Busy GPU samples use a
50% utilization threshold. Available RAM is system-wide.

| Measurement | Dec 4 thread 1 | Dec 4 thread 2 | Dec 8 thread |
| --- | ---: | ---: | ---: |
| Required files fully read / nonce verified | 5 of 5 / yes | 5 of 5 / yes | 5 of 5 / yes |
| T3 wall time (s) | 81.2 | 102.2 | 113.5 |
| API requests / tool calls / tool errors | 14 / 28 / 0 | 20 / 32 / 2 | 29 / 29 / 2 |
| Largest prompt (tokens) | 79,107 | 79,852 | 78,682 |
| Newly evaluated prompt / generated tokens | 76,354 / 5,260 | 75,942 / 7,348 | 75,487 / 7,106 |
| First prefill (tokens / seconds) | 9,086 / 4.66 | 9,083 / 4.77 | 9,276 / 5.55 |
| Total prefill / decode time (s) | 34.7 / 45.4 | 35.2 / 64.3 | 44.0 / 67.0 |
| Prefill / decode throughput (tok/s) | 2,202.5 / 115.9 | 2,155.2 / 114.2 | 1,716.4 / 106.1 |
| Whole-window output throughput (tok/s) | 64.8 | 71.8 | 62.8 |
| MTP accepted / drafted | 2,873 / 4,748 (60.5%) | 4,023 / 6,612 (60.8%) | 4,175 / 5,828 (71.6%) |
| Checkpoints created / restored / max retained | 29 / 3 / 19 | 41 / 2 / 19 | 59 / 4 / 19 |
| Later full re-prefills | 0 | 0 | 0 |
| Routed expert weights assigned to VRAM | 100% | 100% | 100% |
| Peak whole-GPU VRAM used (MiB) | 23,518 | 23,518 | 23,884 |
| Peak server working set (MiB) | 20,706 | 21,130 | 20,506 |
| Peak RAM prompt cache (MiB) | 205 | 205 | 205 |
| Minimum available Windows RAM (MiB) | 283 | 120 | 120 |
| Busy GPU power, median / peak (W) | 142.3 / 173.5 | 141.8 / 173.3 | 140.3 / 156.1 |
| Busy GPU temperature, median / peak (°C) | 63 / 64 | 63 / 65 | 66 / 68 |
| CPU package power, median / peak (W) | 32.8 / 88.5 | 38.8 / 91.0 | 54.2 / 87.2 |

### Context buckets

Each cell gives later prefill / decode tok/s, followed by the number of completed requests.
Later prefill excludes the first request.

| Full prompt context | Dec 4 thread 1 | Dec 4 thread 2 | Dec 8 thread |
| --- | ---: | ---: | ---: |
| 0–32K | 2,301 / 151.3 (3) | 2,264 / 143.6 (5) | 1,816 / 155.4 (10) |
| 32–64K | 2,323 / 131.1 (4) | 2,307 / 128.9 (4) | 1,771 / 146.0 (9) |
| 64–96K | 2,055 / 107.1 (7) | 1,927 / 106.6 (11) | 1,473 / 98.0 (10) |

## Direct API smoke checks

All four checks passed. The long request returned green and 3215 at 125,067 prompt
tokens, with 298 MiB of free whole-GPU VRAM sampled at the end. Token counts are
prompt / reused / generated. Rates are prefill / decode. MTP counts are accepted / drafted.

| Direct API case | Dec 4 tokens | Dec 8 tokens | Dec 4 tok/s | Dec 8 tok/s | Dec 4 MTP | Dec 8 MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 43 / 0 / 73 | 43 / 0 / 107 | 34.8 / 110.5 | 35.9 / 137.7 | 41 / 62 | 71 / 72 |
| Red image | 53 / 13 / 34 | 53 / 13 / 32 | 89.3 / 124.5 | 109.6 / 121.5 | 19 / 28 | 18 / 28 |
| Blue image | 53 / 13 / 46 | 53 / 13 / 52 | 136.3 / 133.6 | 129.8 / 168.3 | 25 / 40 | 33 / 36 |
| Near-128K image and arithmetic | 125,067 / 0 / 466 | 125,067 / 0 / 311 | 1,993.9 / 93.5 | 2,378.9 / 106.2 | 265 / 400 | 194 / 232 |

## Local evidence

The ignored `logs/qwen4/` tree contains the original measurements and the new
run artifacts.

- Agentic run `agentic-20261208T135424Z-t3-qwen4-dec07-mtp/`, including
  `measurements.json`, `requests.json`, the Pi audit and GPU and host samples.
- Short API smoke `smoke-20261208-155255/result.json`.
- Near-128K vision check `long-smoke-20261208-155647/result.json`.
