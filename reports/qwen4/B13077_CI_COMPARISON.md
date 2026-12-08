# Qwen4 b13077 Windows CUDA agentic comparison, 2026-12-08

The two b13077 runs decoded at 148.0 tokens/s combined, up 28.8% from
114.9 tokens/s in the [b12973 baseline](WINDOWS_BASELINE.md). At 64–96K
prompt tokens, combined decode rose from 106.8 to 143.2 tokens/s (+34.1%).
Whole-window output throughput rose from 68.7 to 81.2 tokens/s (+18.1%),
and combined prefill fell from 2,178.6 to 2,138.4 tokens/s (−1.8%).
Combined rates divide total tokens by total time across the two runs.

Both runs completed the same read-only P2 investigation on fixture commit
`32ecd71726fee16f335484c1f95cbce126d461f6`. The two fresh T3 threads used Pi
at high thinking with a unique nonce, full GPU expert placement, Q8 keys and
values, Flash Attention, 128K configured context, one slot, and embedded MTP
at depth 2. Each used its own fresh Windows process and loopback port. The
first one-token warm-up was outside the measured window. The laptop used its
Balanced power scheme, with a 24 GB RTX 5090 Laptop GPU on driver 617.71.
GPU temperature immediately after warm-up was 47 °C and 51 °C, versus 41 °C
and 48 °C for the baseline.

The CPU package, CUDA backend and CUDA runtime ZIPs came from the
[official b13077 CI run](https://github.com/ggml-org/llama.cpp/actions/runs/47883213690).
The runtime DLL archive already on disk matched the CI SHA-256. The assembled
server reported build 13077, commit `9b2d8001a`. The benchmark used the existing
[profile](../../profiles/qwen4.json) with an in-memory runtime override. The
trial scopes and temporary Pi registration were removed after measurement.

| Measurement | b12973 run 1 | b12973 run 2 | b13077 run 1 | b13077 run 2 |
| --- | ---: | ---: | ---: | ---: |
| Required files fully read / nonce verified | 5/5 / yes | 5/5 / yes | 5/5 / yes | 5/5 / yes |
| T3 wall time (s) | 81.2 | 102.2 | 79.8 | 81.3 |
| Completed API requests / tool calls / tool errors | 14 / 28 / 0 | 20 / 32 / 2 | 29 / 30 / 2 | 20 / 28 / 2 |
| Largest prompt (tokens) | 79,107 | 79,852 | 78,569 | 77,223 |
| Newly prefilled / generated tokens | 76,354 / 5,260 | 75,942 / 7,348 | 74,836 / 6,148 | 72,751 / 6,889 |
| First prefill (tokens in s) | 9,086 in 4.66 | 9,083 in 4.77 | 9,271 in 4.91 | 9,270 in 4.43 |
| Total prefill / decode time (s) | 34.7 / 45.4 | 35.2 / 64.3 | 36.0 / 41.4 | 33.0 / 46.7 |
| Prefill / decode throughput (tok/s) | 2,202.5 / 115.9 | 2,155.2 / 114.2 | 2,078.2 / 148.6 | 2,204.1 / 147.5 |
| Whole-window output throughput (tok/s) | 64.8 | 71.8 | 77.3 | 84.9 |
| MTP accepted / drafted | 2,873 / 4,748 (60.5%) | 4,023 / 6,612 (60.8%) | 3,590 / 5,078 (70.7%) | 3,986 / 5,772 (69.1%) |
| Checkpoints created / restored / max retained | 29 / 3 / 19 | 41 / 2 / 19 | 59 / 4 / 19 | 41 / 6 / 19 |
| Later full re-prefills | 0 | 0 | 0 | 0 |
| Routed expert weights assigned to VRAM | 100% | 100% | 100% | 100% |
| Peak whole-GPU VRAM used (MiB) | 23,518 | 23,518 | 23,477 | 23,477 |
| Peak server working set (MiB) | 20,706 | 21,130 | 20,708 | 21,332 |
| Peak RAM prompt cache (MiB) | 205 | 205 | 205 | 205 |
| Minimum available Windows RAM (MiB) | 283 | 120 | 228 | 127 |
| Busy GPU power, median / peak (W) | 142.3 / 173.5 | 141.8 / 173.3 | 139.8 / 191.7 | 142.9 / 172.0 |
| Busy GPU temperature, median / peak (°C) | 63 / 64 | 63 / 65 | 64 / 66 | 67 / 68 |
| CPU package power, median / peak (W) | 32.8 / 88.5 | 38.8 / 91.0 | 52.2 / 88.4 | 38.8 / 103.4 |

| Measurement | b12973 run 1 | b12973 run 2 | b13077 run 1 | b13077 run 2 |
| --- | ---: | ---: | ---: | ---: |
| <32K requests / later prefill / decode | 3 / 2,301.3 / 151.3 | 5 / 2,264.0 / 143.6 | 9 / 2,153.9 / 164.3 | 8 / 2,188.4 / 158.6 |
| 32–64K requests / later prefill / decode | 4 / 2,322.7 / 131.1 | 4 / 2,307.1 / 128.9 | 9 / 2,204.9 / 158.4 | 5 / 2,322.9 / 164.3 |
| 64–96K requests / later prefill / decode | 7 / 2,054.7 / 107.1 | 11 / 1,926.7 / 106.6 | 11 / 1,834.1 / 143.2 | 7 / 2,014.2 / 143.2 |
| ≥96K requests / later prefill / decode | 0 / — / — | 0 / — / — | 0 / — / — | 0 / — / — |

Context bucket rates are in tokens/s. Later prefill excludes the first
request. Busy GPU samples used a 50% utilization threshold. The benchmark
audited the required reads and nonce in all four runs. The tool errors in
the b13077 runs were denials by the read-only policy.

MTP acceptance increased from 60.7% to 69.8% across the two runs per build.
These sessions generated different histories, so the results measure the
runtime and workload together. The largest b13077 prompt was 78,569 tokens.
These two runs do not establish near-128K speed or vision behavior.

Raw measurements are in ignored `logs/qwen4/` directories
`agentic-20261208T142922Z-t3-qwen4-b13077-ci-1/` and
`agentic-20261208T143215Z-t3-qwen4-b13077-ci-2/`. Each has
`measurements.json`, `requests.json`, the T3 run metadata, the Pi tool audit,
and GPU and host samples. The corresponding T3 runs are:

- [Qwen4 b13077 CI · T3 benchmark 1](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:2396875220acb5013ee32112d8fe80b41db948f7c061c00651b1d221ac7d6af1)
- [Qwen4 b13077 CI · T3 benchmark 2](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:171e2db4d204402dc4e06f9f6bbb0aedc16b087cff4d27bfbfcfdb9dc890fd70)
