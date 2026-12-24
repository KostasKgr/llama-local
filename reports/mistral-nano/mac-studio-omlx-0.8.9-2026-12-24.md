# oMLX 0.8.9 rollout on Mac Studio, 2026-12-24

The Mac Studio remained on oMLX 0.8.9 after the combined profile passed
the Pi gateway smokes, direct benchmarks and cold T3 runs at one, two and
four agents. This upgrade used the same checkpoints and serving settings as the
[December 23 oMLX 0.8.8 rollout](mac-studio-2026-12-23.md).

## Runtime and cutover

The Mac Studio had an M5 Ultra, 256 GiB of unified memory and macOS 27.3.
The Mac verified the oMLX universal2 wheel, XGrammar 0.2.9 and both model
artifact sets. The environment used Python 3.12.16, MLX 0.32.5 and
mlx-vlm 0.8.1. Nano used the requantized `oQ4e-mtp` revision
`61c1d01de54b593656b7120aadff1bf0b321c20f`. The launcher kept the
262,144-token context setting, four concurrent requests per engine and
shared cache caps of 36 GiB hot and 48 GiB paged SSD. Startup logs confirmed
Qwen DFlash2 and Nano Lightning MTP. [Combined profile](../../profiles/qwen4-nano-mlx.json)

After the 0.8.8 listener drained, the runtime released port 8000 and its
lock. The 0.8.9 listener loaded both pinned models and returned both aliases
through the existing tunnel and gateway. The new runtime used fresh cache
state. The Mac checkout recorded the deployed runtime pin at `3a26368`,
with `4ac9b75` available as the combined 0.8.8 revision. The previous
Mac-local admin key and inference access policy were
configured in the new runtime before the confirmed Pi tests. The 0.8.8
checkout revision, environment, wheel and cache remained available for
[rollback](../../README.md#qwen4-and-mistral-5-nano-on-apple-silicon).

## Pi acceptance

`task agent:verify` passed 145 tests on the workstation. Sequential Pi
smokes through the private gateway passed discovery, streamed text,
reasoning, a read-tool round trip and vision for each model. In the mixed
run, both Pi requests returned their assigned markers. The Mac recorded
both models active in 23 of the 36 samples during that run.

In the truncated-tool test, Qwen generated the same 179-token read call
in two deterministic controls. Pi executed the read and returned the
fixture marker in each control. With `max_tokens` set to 178, oMLX ended
the stream with `finish_reason` set to `length`. Pi recorded a length stop
and executed no tool. The server buffered the tool call and emitted no
partial arguments on the capped run.

## Direct text benchmarks

The Nano runs used the Mac loopback endpoint, `max` reasoning and the
profile's sampling settings. Qwen remained resident. The times and rates
come from server usage reports. A single run at each prompt size gives a
regression check for the original workload. Throughput varies with the
generated sequence.

| Case | Rendered prompt | Cached prompt | Output | First token | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 190K cold | 190,001 | 0 | 44 | 41.77 s | 4,549 tok/s | 114 tok/s |
| 190K warm | 190,001 | 190,000 | 112 | 2.49 s | One new token | 138 tok/s |
| 30K decode | 30,001 | 0 | 3,000 | 6.24 s | 4,807 tok/s | 128 tok/s |
| 60K decode | 60,001 | 0 | 3,000 | 12.86 s | 4,665 tok/s | 125 tok/s |
| 128K decode | 131,073 | 0 | 3,000 | 28.07 s | 4,670 tok/s | 139 tok/s |

Both 190K runs returned their markers. The three decode runs reached the
3,000-token cap with a length stop. The context probe returned its marker
with a 258,048-token prompt and a 4,096-token output allowance. The same
prompt with a 4,100-token allowance was accepted and finished within the
total window. A 262,148-token prompt received HTTP 400 with
`context_length_exceeded`.

Qwen returned the expected marker on two runs of a 12,060-token prompt.
The second run reused 12,055 prompt tokens in the new cache. Mac swap
usage was zero before cutover and after the direct benchmarks.

## T3 coding-agent benchmark

The runs used sandboxed Pi, Nano at `max`, and the same five-file
repository fixture as the 0.8.8 baseline. The fixture files matched
commit `a7224e44c5de650a7c6f718a8dc20bcbd67f62dd`. Each run passed the
five-file read audit and returned its assigned marker. Cold groups
used new markers and could reuse the common prompt prefix. The operator
skipped the warm repeats before the first warm run completed.

Group throughput divides generated tokens by elapsed wall time from
the first thread start to the last finish, including tool and queue
time. Peak memory is the sampled process footprint for both models.

| Group | Completed | Wall time | Peak decoding | Peak waiting | New input | Cached input | Output | Output tok/s | Peak memory | Tool errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× cold | 1/1 | 139.93 s | 1 | 0 | 137,039 | 723,613 | 13,825 | 98.80 | 139.93 GiB | 0 |
| 2× cold | 2/2 | 257.35 s | 2 | 1 | 234,415 | 2,506,403 | 26,893 | 104.50 | 155.21 GiB | 0 |
| 4× cold | 4/4 | 494.57 s | 4 | 2 | 574,515 | 7,981,046 | 68,146 | 137.79 | 173.14 GiB | 5 |

| Thread | Wall time | Requests | Max prompt | Newly evaluated | Cached input | Output | Reasoning | Tool calls | Tool errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [oMLX 0.8.9 Nano 1× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:2bf46955b0e3c9b10a7747af19dc8b96d9831d5ca48b4e5d512b0ac1daece282) | 139.93 s | 12 | 128,888 | 137,039 | 723,613 | 13,825 | 10,220 | 60 | 0 |
| [oMLX 0.8.9 Nano 2× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:80681e0fbc4b2e6ca90537c00d350e18237060accc6f89d901ecf13b3c642597) | 257.35 s | 22 | 113,271 | 111,691 | 1,203,840 | 15,230 | 11,500 | 52 | 0 |
| [oMLX 0.8.9 Nano 2× cold B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:5b54c1069ed0d28c6aa6995c00aff3d938c3edc6769e1a15d86665336bfe56ce) | 228.42 s | 20 | 126,990 | 122,724 | 1,302,563 | 11,663 | 7,529 | 69 | 0 |
| [oMLX 0.8.9 Nano 4× cold A](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:0af88e44f4bb4745039c728714e28d6a5db17fae416a7a3c5e2a3ba82bdf0b95) | 493.75 s | 21 | 134,404 | 132,345 | 1,600,725 | 17,977 | 13,632 | 82 | 4 |
| [oMLX 0.8.9 Nano 4× cold B](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:77481c57607f606936b09ebb89d78342d57941c3c22a87550ea662ed0820fabf) | 494.49 s | 30 | 134,879 | 136,457 | 2,188,118 | 17,525 | 12,236 | 65 | 1 |
| [oMLX 0.8.9 Nano 4× cold C](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:483a58f4bbb18f32b95e0e06b68315ec65816b81b37b2391a7b42e886d498c46) | 479.73 s | 22 | 162,974 | 161,256 | 2,097,114 | 16,595 | 12,319 | 61 | 0 |
| [oMLX 0.8.9 Nano 4× cold D](t3-thread://v2/af93199b-2123-4d3f-8b8d-2f8f1197fd11/mcp:launch:5f74b6532f946e546ab79a1b5da224a404afd0c63f84d2bb01c29e5159d59cf9) | 472.46 s | 27 | 142,014 | 144,457 | 2,095,089 | 16,049 | 11,260 | 62 | 0 |

The largest prompt in a four-thread group was 162,974 tokens.
Four simultaneous 262,144-token requests remain unverified. The
agents chose their own tool calls and response lengths, which makes
these measurements sensitive to the individual runs.

Two agents recovered from five file or shell errors in the four-thread
run. The Mac reported zero swap used after testing. The
[benchmark charts](mac-studio-omlx-0.8.9-2026-12-24-charts.html) show
prefill and decode rates in two-second buckets from observed progress.
Short phases and unsampled request tails can be undercounted.

Raw activity, request traces and Pi session audits are in the workstation's
ignored `logs/qwen4-nano-mlx/upgrade-omlx-089-20261224T132904Z/` directory.

## Rollback artifact cleanup

On 2026-12-24, after operator approval, the Mac removed 49.85 GiB of
retired oMLX 0.8.8 files under `~/AI/llama-local/`.

| Path | Allocated size |
| --- | ---: |
| `runtimes/omlx-0.8.8/`, including 47.99 GiB of SSD cache | 49.81 GiB |
| `downloads/omlx-0.8.8-cp312-cp312-macosx_15_0_universal2.whl` | 40.84 MiB |
| `runtimes/omlx-0.8.8.lock` | 0 bytes |

The oMLX 0.8.9 listener kept PID 82305 and its own cache directory. Both
models passed the Pi gateway smoke again, including reasoning, a read-tool
round trip and vision. Restoring the combined 0.8.8 profile requires a
runtime reinstall and fresh cache initialization.
