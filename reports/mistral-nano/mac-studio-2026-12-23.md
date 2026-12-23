# Mistral 5 Nano on Mac Studio, 2026-12-23

The combined oMLX listener loaded Qwen4 and Mistral 5 Nano on one process.
Both models passed text streaming, reasoning, a read-tool round trip and
vision through the private Pi endpoint. The Mac scheduler observed active
requests for both models during the mixed Pi smoke.

## Configuration

| Setting | Value |
| --- | --- |
| Mac | M5 Ultra, macOS 27.3, 256 GiB unified memory |
| Runtime | oMLX 0.8.8 Python 3.12 universal2 wheel, MLX 0.32.5, mlx-vlm 0.8.1 |
| Nano weights | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` at `61c1d01de54b593656b7120aadff1bf0b321c20f` |
| Nano settings | Lightning MTP, native rendering, max reasoning, 262,144 configured prompt window and 16,384 default output allowance |
| Qwen settings | Existing pinned checkpoint and DFlash2, 262,144 context |
| Scheduler and cache | Four requests per engine, balanced memory guard, 36 GiB shared hot cache, 48 GiB shared paged SSD cache |
| Mac listener | `127.0.0.1:8000`, forwarded through the existing tunnel |
| Private Pi model IDs | `mac-studio/mistral-nano`, `mac-studio/qwen4-35b-a3b-mlx` |

The CLI verified both models' weight files, the Nano shard index and MTP
tensors, and the pinned runtime. The two loaded models accounted for
118.30 GiB in oMLX's admission estimate. Its startup log reported
10.00 KiB/token for Nano and 22.73 KiB/token for Qwen. These are estimates for
the target KV caches. [Combined profile](../../profiles/qwen4-nano-mlx.json)
[Model pins](../../manifests/models.json)

The coordinator restart used the installed profiles. Bolt and Bonsai were
omitted because their pinned workstation weight files were already missing.
The gateway preserved the other eight model IDs and added Nano. The
Mac admin activity credential stayed on the Mac.

The active workstation selection can be reproduced with:

```bash
python3 llama.py swap start --with-mistral-nano \
  --profiles swift15 gyros qwen4 qwen4-cyber seppia \
  cohere-transcribe-2 cohere-transcribe-2-nano
```

## Pi acceptance

| Case | Qwen4 | Mistral 5 Nano |
| --- | --- | --- |
| Gateway discovery and streamed text | Pass | Pass |
| Reasoning and read-tool result | Pass | Pass |
| Simple client image | Red and blue | Red |
| Overlapping inference with the other model | Pass | Pass |

Pi's Nano registration mapped the shared default effort to `max`. A
local protocol check observed `reasoning_effort: max` both with the default
and with the explicit preset. The Nano API and T3 workloads used explicit
`max`.

## Direct text benchmarks

All rows used the Mac loopback endpoint with Nano's default sampling and
explicit `max` reasoning. The idle Qwen model remained resident.

| Case | Rendered prompt | Cached prompt | Output | First token | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 190K cold | 190,001 | 0 | 86 | 43.11 s | 4,408 tok/s | 105 tok/s |
| 190K warm | 190,001 | 190,000 | 85 | 2.53 s | One new token | 116 tok/s |
| 30K decode | 30,001 | 0 | 3,000 | 6.24 s | 4,810 tok/s | 131 tok/s |
| 60K decode | 60,001 | 0 | 3,000 | 12.93 s | 4,640 tok/s | 131 tok/s |
| 128K decode | 131,073 | 0 | 3,000 | 28.72 s | 4,564 tok/s | 125 tok/s |

Both 190K runs returned the expected end-of-prompt marker. Each decode run
reached the requested 3,000-token cap, with 2,999 tokens attributed to
reasoning by the server.

A 258,048-token prompt with a 4,096-token output allowance returned its
marker. A 4,100-token allowance on the same prompt was accepted and actual
generation ended within 262,144 total tokens. A 262,148-token prompt received
HTTP 400 with `context_length_exceeded`. These results establish the prompt
limit and the observed usage. oMLX accepted a requested combined budget
above the advertised total.

## T3 coding-agent benchmark

The tests used T3's existing sandboxed Pi instance and the read-only
`llama-local/mac-studio/mistral-nano` selection at `max`. The test
project contained verified copies of these files from the repository
investigation fixture at commit `a7224e44c5de650a7c6f718a8dc20bcbd67f62dd`.

- `apps/server/src/orchestration-v2/ThreadLaunchService.ts`
- `apps/server/src/orchestration-v2/ProviderTurnStartService.ts`
- `apps/server/src/orchestration-v2/ProviderSessionManager.ts`
- `apps/server/src/provider/ProviderRegistry.ts`
- `apps/server/src/provider/Drivers/ClaudeDriver.ts`

Each thread was asked to trace the Claude launch handoff, cite the source
and return its assigned marker. The transcript audit checked successful
reads of all five files, the marker, and the selected reasoning effort.
The cold groups used distinct markers. The warm groups repeated the
prompts in fresh threads. The cold labels denote fresh task markers. The
common system and tool prefix was reused in the later cold groups and in
the warm groups. The workflow retains model-controlled variation in tool
calls and response length.

### T3 measurement tables

Group throughput divides generated tokens by the common interval from the
first thread start to the last finish. It includes tool and queue time. The
peak memory column is the sampled process footprint for both resident
models. Median time to first token comes from server stream timings.

| Group | Completed | Wall time | Peak decoding | Prefill tokens | Output tokens | Output tok/s | Median first token | Peak process memory | Tool errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× cold | 1/1 | 203.25 s | 1 | 132,662 | 15,892 | 78.19 | 0.97 s | 139.54 GiB | 0 |
| 2× cold | 2/2 | 277.07 s | 2 | 240,585 | 28,813 | 103.99 | 1.59 s | 156.38 GiB | 0 |
| 4× cold | 4/4 | 460.19 s | 4 | 502,696 | 64,073 | 139.23 | 2.27 s | 172.37 GiB | 1 |
| 1× warm | 1/1 | 155.20 s | 1 | 131,727 | 13,500 | 86.99 | 1.44 s | 159.34 GiB | 0 |
| 2× warm | 2/2 | 288.54 s | 2 | 266,300 | 29,077 | 100.77 | 2.03 s | 169.79 GiB | 0 |
| 4× warm | 4/4 | 456.73 s | 4 | 508,309 | 57,261 | 125.37 | 1.57 s | 175.24 GiB | 1 |

| Thread | Wall time | API requests | Max prompt | Newly evaluated | Cached input | Output | Reasoning | Tool calls | Tool errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nano 1× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:c22a6714-b0d8-44fa-a0f3-d842be59dd02) | 203.25 s | 33 | 123,147 | 132,662 | 2,261,670 | 15,892 | 11,844 | 60 | 0 |
| [Nano 2× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:a19e5306-6807-4610-9f7c-aee237d044eb) | 248.48 s | 18 | 117,850 | 114,047 | 1,136,923 | 12,579 | 9,244 | 40 | 0 |
| [Nano 2× cold B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:5b7c7bf9-7412-4244-a24a-ba857c801213) | 277.07 s | 22 | 122,853 | 126,538 | 1,304,540 | 16,234 | 12,154 | 48 | 0 |
| [Nano 4× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:921710a3-f3e1-46f1-ba05-ef1b387e224f) | 440.57 s | 15 | 136,476 | 135,887 | 1,057,593 | 15,943 | 11,694 | 66 | 0 |
| [Nano 4× cold B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:537285bc-3956-4c1a-ad42-7beccced1c0a) | 458.93 s | 22 | 126,400 | 122,247 | 1,561,038 | 16,829 | 12,373 | 51 | 0 |
| [Nano 4× cold C](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:8ed1e47b-6435-4ee5-b897-901f34ad4cb7) | 460.06 s | 24 | 128,590 | 130,306 | 1,691,931 | 16,916 | 11,791 | 91 | 0 |
| [Nano 4× cold D](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:1ee823db-bb86-4a04-b69c-466a322f7bad) | 421.54 s | 25 | 119,940 | 114,256 | 1,702,195 | 14,385 | 9,936 | 50 | 1 |
| [Nano 1× warm A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:b2552c2d-edfd-4391-9782-989d3f2c2636) | 155.20 s | 21 | 129,877 | 131,727 | 1,601,364 | 13,500 | 9,070 | 74 | 0 |
| [Nano 2× warm A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:812441bc-598c-46bf-9e24-a9129eda62f5) | 288.42 s | 16 | 134,351 | 132,340 | 967,980 | 17,818 | 13,275 | 64 | 0 |
| [Nano 2× warm B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:0da7dff0-dc4a-4f7d-bb43-d32cda4d5924) | 248.08 s | 22 | 139,371 | 133,960 | 1,605,414 | 11,259 | 7,299 | 66 | 0 |
| [Nano 4× warm A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:d798c873-d4cf-40fa-84c4-8b35e372bbb7) | 397.38 s | 21 | 133,959 | 130,572 | 1,667,778 | 13,271 | 9,438 | 58 | 1 |
| [Nano 4× warm B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:037f4a8a-ab27-4ef2-8000-b5250a4d260b) | 456.73 s | 31 | 127,403 | 128,693 | 2,338,827 | 18,501 | 13,763 | 69 | 0 |
| [Nano 4× warm C](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:7325ece2-995f-4437-a557-a5c3791c6cf0) | 415.78 s | 28 | 133,812 | 133,596 | 2,148,613 | 13,938 | 9,882 | 67 | 0 |
| [Nano 4× warm D](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:dbe14024-e400-457a-bfa0-35b78c5fbe8e) | 351.58 s | 15 | 120,255 | 115,448 | 871,925 | 11,551 | 7,640 | 58 | 0 |

The [charts](mac-studio-2026-12-23-charts.html) show 2-second observed
token-rate buckets for the direct probes and the three cold-labelled
T3 groups. Short prefill phases and the tails of requests can fall between
samples. Request-level totals in the tables come from usage reports.
The [shareable infographic](mac-studio-2026-12-23-infographic.png) summarizes
the results in a single PNG.

## Reproduction

Use the [combined Mac launch instructions](../../README.md#qwen4-and-mistral-5-nano-on-apple-silicon)
and verify the gateway models before benchmarking. Run the
[Pi smoke](../../experiments/pi_smoke.py) against both gateway IDs with the
Mac's tunnel as the health endpoint. Use the
[oMLX benchmark](../../experiments/omlx_benchmark.py) on the Mac at
`127.0.0.1:8000`, with the combined profile's local settings for admin
activity. The `prefill`, `boundary`, and `decode` modes retain server usage,
first-token time and sampled token counters. The
[chart generator](../../experiments/omlx_chart.py) uses these samples and
the recorded T3 windows.

Raw results are under ignored
`logs/qwen4-nano-mlx/rollout-20261223T104220Z/` on the workstation. The
tables describe the measured outcome independently of the raw traces.

## Restart and rollback

The combined process reloaded both models after a controlled restart.
The first launch attempt reached the closed port before the old process
released its runtime lock. Starting after the lock drained succeeded.
Both Pi gateway smokes passed again, including Qwen's original unqualified
registration. The Mac reported zero swap used after the run. The peak
sampled process footprint was 175.24 GiB in the warm four-thread group.

The active sandboxed Pi registry differs from its previous configuration
only by the Nano model entry. The rollback copy is at
`~/.config/pi-sandbox/rollout-backups/mistral-nano-2026-12-23.json` on
the workstation.

After operator approval, the rollout removed these Mac rollback files
under `~/AI/llama-local/` on 2026-12-23. The combined server kept the
same PID, and both models passed the Pi gateway smoke again.

| Path | Observed disk use |
| --- | ---: |
| `runtimes/omlx-0.8.6/`, including old Qwen state and caches | 50.35 GiB |
| `downloads/omlx-0.8.6-cp312-cp312-macosx_15_0_universal2.whl` | 40.96 MiB |
| `runtimes/omlx-0.8.6.lock` | 0 bytes |

The [standalone Qwen procedure](../../README.md#qwen4-and-mistral-5-nano-on-apple-silicon)
now reinstalls oMLX 0.8.6 and starts with fresh state. The Qwen checkpoint,
DFlash2 drafter, and XGrammar wheel remain available. Workstation
`task agent:verify` passed all 145 tests during rollout.
