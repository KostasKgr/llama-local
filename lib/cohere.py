"""Pinned Cohere transcription backend for llama-swap."""
import os
import subprocess

from . import core

PROFILE = 'cohere-transcribe-2'
NANO_PROFILE = 'cohere-transcribe-2-nano'
IMAGE = ('vllm/vllm-openai@sha256:'
         'e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901')
MODELS = {
    PROFILE: ('CohereLabs/cohere-transcribe-2.0-vllm', 'faabecdb2427a8a7d2ea1715927cb8cf8caf4f25'),
    NANO_PROFILE: ('CohereLabs/cohere-transcribe-2.0-nano-vllm', 'afd6933fb4202af436a027b70aa3f8cab490769c'),
}
MODEL_FILES = ('chat_template.jinja', 'config.json', 'generation_config.json', 'model.safetensors',
               'processor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')
OWNER_LABEL = 'io.llama-local.cohere'


def container_name(profile, token=None):
    return f'{profile}-{token}' if token else profile


def snapshot(profile):
    model, revision = MODELS[profile]
    return f"hub/models--{model.replace('/', '--')}/snapshots/{revision}"


def cache_dir():
    return core.ROOT / 'downloads' / 'cohere-transcribe'


def cache_mount():
    return f'type=bind,source={cache_dir()},target=/huggingface'


def command(profile, name, port):
    if profile == NANO_PROFILE:
        try:
            cache_mib = int(os.environ.get('COHERE_NANO_KV_CACHE_MIB', '128'))
            if cache_mib <= 0:
                raise ValueError
        except ValueError:
            raise ValueError('COHERE_NANO_KV_CACHE_MIB must be a positive integer') from None
        # vLLM checks the utilization budget at initialization even with a fixed KV cache.
        limits = ['--gpu-memory-utilization', '0.08', '--kv-cache-memory-bytes', str(cache_mib * 1024**2),
                  '--max-num-seqs', '10', '--max-num-batched-tokens', '512']
    else:
        limits = ['--gpu-memory-utilization', '0.45',
                  '--max-num-seqs', '8', '--max-num-batched-tokens', '4096']
    return [
        'docker', 'run', '--rm', '--pull', 'never', '--name', name,
        '--label', f'{OWNER_LABEL}={name}', '--gpus', 'all', '--ipc', 'host',
        '--publish', f'127.0.0.1:{port}:8000',
        '--mount', cache_mount(),
        '--mount', f'type=volume,source=llama-local-{profile}-cuda,target=/root/.nv/ComputeCache',
        '--mount', f'type=volume,source=llama-local-{profile}-triton,target=/root/.triton/cache',
        '--env', 'HF_HOME=/huggingface',
        '--env', 'VLLM_USE_V2_MODEL_RUNNER=1',
        '--env', 'VLLM_MAX_AUDIO_PREPROCESS_WORKERS=1',
        '--env', 'VLLM_MAX_AUDIO_DECODE_DURATION_S=4000',
        '--env', 'VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700',
        '--env', 'VLLM_MAX_AUDIO_DECODE_BYTES=536870912',
        IMAGE, f'/huggingface/{snapshot(profile)}', '--served-model-name', profile,
        '--trust-remote-code', '--enforce-eager', '--disable-flashinfer-autotune', *limits,
    ]


def install(profile):
    model, revision = MODELS[profile]
    subprocess.run(['docker', 'pull', IMAGE], check=True)
    cache_dir().mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'docker', 'run', '--rm', '--pull', 'never', '--user', f'{os.getuid()}:{os.getgid()}',
        '--mount', cache_mount(), '--env', 'HF_HOME=/huggingface', '--entrypoint', 'hf',
        IMAGE, 'download', model, *MODEL_FILES, '--revision', revision,
    ], check=True)
    preflight(profile)


def preflight(profile):
    result = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE],
                            capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise ValueError(f'Cannot use the Cohere image. Run llama.py install {profile}. '
                         + result.stderr.strip())
    model_dir = cache_dir() / snapshot(profile)
    if any(not (model_dir / filename).is_file() for filename in MODEL_FILES):
        raise ValueError(f'Cohere model files are missing. Run llama.py install {profile}.')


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
