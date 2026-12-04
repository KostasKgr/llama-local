# Adding a local model

Use this runbook to add a model or runtime variant as a separate profile, verify
it on the target machine, and expose its API alias to clients. Use the existing
loader and keep other profiles' pins and measured settings intact. Measurements
belong in a model report under [reports/](../reports/).

## 1. Choose a runtime and pin the artifacts

Check that the runtime supports the architecture, tensor types and transforms,
chat template, projector, and speculation mode you intend to use. Check GPU
compatibility and budget for model weights, runtime buffers, KV cache, vision,
and draft inference. On Windows, budget host RAM separately for mapped tables,
checkpoints and the prompt cache.

| What to add | Where it lives |
| --- | --- |
| Target GGUF, all shards, vision projector, and any separate drafter | [Model manifest](../manifests/models.json) |
| llama.cpp release archives and bundled CUDA libraries | [Runtime manifest](../manifests/runtimes.json) |
| Strata runtime and preparation inputs | [Strata manifest](../manifests/strata.json) and [operating guide](strata.md#install-and-verify) |

Use immutable upstream URLs, SHA-256 digests and byte sizes. For a Hugging Face
GGUF, use the repository commit in the download URL and verify the LFS object's
SHA-256 and size. For a GitHub runtime, use the release asset URL, digest and
byte size. Set manifest file paths relative to their managed artifact
directories. Keep split GGUF filenames and adjacency, and point the profile at
the first shard.

For Windows-native llama.cpp, use the Windows x64 CUDA release ZIP and its
matching CUDA DLL ZIP. Store artifacts on local NTFS through `LLAMA_WINDOWS_ROOT`
and use WSL interop to run the Windows executable. The Linux installer uses a
tar archive layout. See [Windows-native profiles](../README.md#windows-native-profiles)
and the [installer](../lib/core.py) for the enforced layouts and device checks.

## 2. Add the profile and wire it into the launcher

Create `profiles/newmodel.json` using [Qwen4](../profiles/qwen4.json) as the
Windows example for split GGUF, CPU vision, embedded MTP and explicit reasoning.
Choose a unique API alias. Set context, slots, batch and microbatch, target and
draft KV formats, host prompt cache and checkpoints, and loading behavior for
the tested hardware. The configured context includes conversation history,
images, reasoning and the answer. Reserve space for generated tokens when
choosing the client's output allowance.

Add the profile to `core.PROFILES` in [lib/core.py](../lib/core.py). The entry
selects the environment-variable prefix and permitted speculation mode. The
launcher derives the production scope from the profile name. Use
`spec: "none"` for ordinary decoding, `draft-mtp` for an embedded MTP head, or
`draft-dflash` with a pinned separate drafter. Keep `draft_max` positive even
when speculation is disabled, as required by the loader. For vision, pin the
matching projector and set `mmproj`. Use `mmproj_offload: false` for CPU
encoding when testing confirms it fits the workload. Keep model-specific host tensor
placement and lazy loading in the new profile. Qwen4 shows how to keep a large
n-gram lookup table off the GPU while retaining full expert placement.

Set sampling from the model card and verify the template's actual reasoning
controls. Store server defaults in the profile and advertise supported
modalities, tools, output limits and effort settings in its `opencode` object.
Both client registrars read that metadata. Use an empty variant map to suppress
inferred OpenCode presets when the serving setup provides none.

Update the [argument and preflight tests](../tests/test_core.py) for
model-specific flags, enabling and disabling speculation, or required
artifacts. Add the profile's dry-run check to [taskfile.yml](../taskfile.yml).
If you add a top-level launcher, use [start_bolt35.sh](../start_bolt35.sh) as an
example and include the new launcher in Task's shell syntax checks.

## 3. Install and validate the model

Run from the repository root. Replace `newmodel` with the profile name.

```bash
model_profile=newmodel
task agent:verify
python3 llama.py start "$model_profile" --dry-run
python3 llama.py install "$model_profile"
python3 llama.py verify "$model_profile"
```

Inspect the resolved command for the device/runtime, projector, context,
sampling, reasoning and draft settings you expect. On Windows the install also
records the binary version and CUDA device discovery in the runtime's
`installation.json`.

If a large download stalls, rerun `install` to resume its `.part` file. For a
repeated transfer failure, fetch the same pinned URL to staging on local NTFS
using a resumable downloader. Windows-native curl is an option when the WSL
transfer stalls. If fetching ranges, check each range and assemble the file in
byte order. Verify the complete byte size and SHA-256 before placing it at the
manifest's final path, then rerun the normal install and verify commands.

Check that the GPU and trial port are free before running the live test. With an
idle llama-swap on the default port, set the profile's port environment override
to a spare port for the smoke. For Windows on mirrored WSL, check listeners
without binding the candidate port from Linux. A Linux bind-and-release can
temporarily reserve it on Windows. The
[port notes](../README.md#windows-native-profiles) explain the launcher wait.

```bash
python3 llama.py smoke "$model_profile"
```

Run live checks sequentially. The smoke owns its trial process and cleanup.
Check the answer, health, alias, and vision when enabled. Adapt the test request
to exercise the intended thinking default and leave enough output for reasoning
before the final answer. For speculation, inspect the server log for draft
initialization and accepted tokens. Run a separate, representative near-limit
request if long context is part of the target, including an image if that is part
of the intended workload.

## 4. Expose the alias to clients

Use [standalone serving](../README.md#local-llamacpp-inference) or the
[llama-swap coordinator](../README.md#on-demand-serving-with-llama-swap). For
on-demand serving, choose the new profile with `swap start --profiles`, or add
it to `PROFILES` in [lib/swap.py](../lib/swap.py) if it belongs in the default
group. Update group, backend-port and owned-cleanup expectations in
[test_swap.py](../tests/test_swap.py) and [test_strata.py](../tests/test_strata.py).
Inspect `python3 llama.py swap config` before applying the selection. For a live
coordinator, check `/v1/models` and scope status, wait for an idle window, then
restart that coordinator using the documented swap commands and the intended
ports and profiles. Check `/v1/models` again for the new alias and the other
selected aliases.

Register the alias with the clients that should use it. Review the dry run for
the endpoint, context, output allowance and supported capabilities.

```bash
python3 llama.py pi add "$model_profile" --dry-run
python3 llama.py pi add "$model_profile"
pi --list-models llama-local

# If also serving OpenCode
python3 llama.py opencode add "$model_profile" --dry-run
python3 llama.py opencode add "$model_profile"
```

Pi normally uses the shared provider endpoint. Use `--model-base-url` to point
just the new model at another endpoint, such as a trial server. In OpenCode,
a provider endpoint change affects all of its models. Use a separate
`--config` for an independent endpoint. Use `--update` when you intend to
change conflicting values. See the
[Pi](../README.md#pi-registration) and
[OpenCode](../README.md#opencode-registration) instructions for config paths,
advertised limit overrides and backup restoration. Reload the model list in an
existing client session after registration. If Pi lists the alias and T3 still
reports it unavailable, refresh or recheck T3's Pi provider catalog before
launching a thread.

Send a small request using the registered alias to load the model through the
proxy. Then test the same inference endpoint with the client smoke. For a
Windows llama.cpp backend behind the default local proxy, the commands below
split the inference URL from the backend's JSON health URL. Use the configured
client endpoint and private backend port if they differ on your machine.

```bash
model_alias=example-model-alias
pi --provider llama-local --model "$model_alias" --no-session --no-tools --print \
  'What is 17 times 23? Give the final integer.'
python3 experiments/pi_smoke.py "$model_profile" \
  --base-url http://127.0.0.1:1235/v1 --health-url http://127.0.0.1:1257
```

The split is needed because llama-swap's public health response is plain text.
Use the corresponding private WSL port for a Linux backend. Check streamed
output, thinking, the read-tool round trip and vision if advertised. Confirm an
actual request through the registered endpoint when it differs from the local
proxy URL. If the test loaded an otherwise idle model, use the dashboard's
per-model unload after the request finishes to release GPU memory.

## 5. Record a baseline and keep a rollback path

Use the [agentic benchmark runbook](../README.md#swift-benchmark-runbook) for
sequential T3/Pi repeats. For another llama.cpp profile, select it with
`agentic_bench.py start --profile` and select its registered alias and intended
thinking effort explicitly in each fresh T3 thread. Use the same investigation
prompt and record the prompt cap, then finalize each bracket with
`agentic_bench.py finish`. For an isolated instance, register only that model
against the trial endpoint, use the matching profile port override for benchmark
warm-up, and scope cleanup to the trial.
Audit actual tool results and the final answer against the fixture, then restore
temporary client configuration and fixture policy. The
[Qwen4 report](../reports/qwen4/WINDOWS_BASELINE.md) shows the direct API, T3 and
expert-placement evidence to record.

Keep the recorded runtime, quantization and effective settings together with
correctness, throughput, memory headroom, prompt-cache and checkpoint metrics,
expert placement, and draft acceptance. Read placement from the backend logs.
Keep Windows shared GPU memory, available host RAM and CUDA expert placement
as distinct measurements. Follow the [repository rules](../AGENTS.md) for
keeping raw logs and downloaded artifacts outside Git.

For rollback, unload the new model and restart the idle coordinator with its
previous profile selection. Restore the client registration backup if needed.
Keep the earlier runtime and model pins available so the previous profile can
be verified and served again.
