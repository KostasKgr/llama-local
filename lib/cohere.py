"""Pinned Cohere transcription backend for llama-swap."""
import os
import subprocess

from . import core

PROFILE = 'cohere-transcribe-2'
IMAGE = ('vllm/vllm-openai@sha256:'
         'e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901')
MODEL = 'CohereLabs/cohere-transcribe-2.0-vllm'
REVISION = 'faabecdb2427a8a7d2ea1715927cb8cf8caf4f25'
SNAPSHOT = f"hub/models--{MODEL.replace('/', '--')}/snapshots/{REVISION}"
MODEL_FILES = ('chat_template.jinja', 'config.json', 'generation_config.json', 'model.safetensors',
               'processor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')
OWNER_LABEL = 'io.llama-local.cohere'


def container_name(token=None):
    return f'{PROFILE}-{token}' if token else PROFILE


def cache_dir():
    return core.ROOT / 'downloads' / 'cohere-transcribe'


def cache_mount():
    return f'type=bind,source={cache_dir()},target=/huggingface'


def command(name, port):
    return [
        'docker', 'run', '--rm', '--pull', 'never', '--name', name,
        '--label', f'{OWNER_LABEL}={name}', '--gpus', 'all', '--ipc', 'host',
        '--publish', f'127.0.0.1:{port}:8000',
        '--mount', cache_mount(),
        '--mount', f'type=volume,source=llama-local-{PROFILE}-cuda,target=/root/.nv/ComputeCache',
        '--mount', f'type=volume,source=llama-local-{PROFILE}-triton,target=/root/.triton/cache',
        '--env', 'HF_HOME=/huggingface',
        '--env', 'VLLM_USE_V2_MODEL_RUNNER=1',
        '--env', 'VLLM_MAX_AUDIO_PREPROCESS_WORKERS=1',
        '--env', 'VLLM_MAX_AUDIO_DECODE_DURATION_S=4000',
        '--env', 'VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700',
        '--env', 'VLLM_MAX_AUDIO_DECODE_BYTES=536870912',
        IMAGE, f'/huggingface/{SNAPSHOT}', '--served-model-name', PROFILE,
        '--trust-remote-code', '--gpu-memory-utilization', '0.45',
        '--max-num-seqs', '8', '--max-num-batched-tokens', '4096', '--enforce-eager',
        '--disable-flashinfer-autotune',
    ]


def install():
    subprocess.run(['docker', 'pull', IMAGE], check=True)
    cache_dir().mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'docker', 'run', '--rm', '--pull', 'never', '--user', f'{os.getuid()}:{os.getgid()}',
        '--mount', cache_mount(), '--env', 'HF_HOME=/huggingface', '--entrypoint', 'hf',
        IMAGE, 'download', MODEL, *MODEL_FILES, '--revision', REVISION,
    ], check=True)
    preflight()


def preflight():
    result = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE],
                            capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise ValueError(f'Cannot use the Cohere image. Run llama.py install {PROFILE}. '
                         + result.stderr.strip())
    snapshot = cache_dir() / SNAPSHOT
    if any(not (snapshot / filename).is_file() for filename in MODEL_FILES):
        raise ValueError(f'Cohere model files are missing. Run llama.py install {PROFILE}.')


def owned_container(name):
    result = subprocess.run(['docker', 'ps', '--all', '--quiet', '--filter', f'label={OWNER_LABEL}={name}',
                             '--filter', f'name=^/{name}$'], check=True, capture_output=True,
                            text=True, timeout=10)
    return result.stdout.strip()


def stop(name):
    container = owned_container(name)
    if not container:
        return
    subprocess.run(['docker', 'stop', '-t', '10', container], timeout=20)
    # A container interrupted before startup can remain in Created state despite --rm.
    if owned_container(name) == container:
        result = subprocess.run(['docker', 'rm', '--force', container], timeout=15)
        if result.returncode and owned_container(name) == container:
            result.check_returncode()
