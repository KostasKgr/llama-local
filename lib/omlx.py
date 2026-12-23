"""Foreground oMLX serving with a pinned wheel and local model files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess

from . import core


def validate(profile):
    unsupported = profile.keys() & (core.FIELDS.keys() - {'context', 'parallel', 'port', 'spec'})
    if unsupported:
        raise ValueError('Unsupported oMLX settings: ' + ', '.join(sorted(unsupported)))
    if profile['spec'] not in ('dflash2', 'draft-mtp', 'none'):
        raise ValueError('oMLX speculation must be dflash2, draft-mtp or none')
    if profile['context'] < 16 or profile['parallel'] < 1 or not 1 <= profile['port'] <= 65535:
        raise ValueError('Invalid oMLX context, concurrency or port')
    if profile['opencode']['output_tokens'] > profile['context']:
        raise ValueError('oMLX output allowance exceeds context')
    if 'companion' in profile and profile['companion'] != 'qwen4-mlx':
        raise ValueError('Unsupported oMLX companion profile')


def require_mac():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise ValueError('The oMLX profile requires an Apple Silicon Mac')


def runtime(profile):
    return core.ROOT / 'runtimes' / profile['runtime']


def lock_path(profile):
    return runtime(profile).parent / (profile['runtime'] + '.lock')


def executable(profile):
    return runtime(profile) / 'bin' / 'omlx'


def state(profile):
    return runtime(profile) / 'state' / profile['scope'] / profile['spec']


def model_dir(profile):
    return core.ROOT / 'models' / Path(profile['model']).parent


def command(profile):
    scan_root = state(profile) / 'models' if 'companion' in profile else model_dir(profile).parent
    return [str(executable(profile)), 'serve', '--model-dir', str(scan_root),
            '--base-path', str(state(profile)), '--host', '127.0.0.1', '--port', str(profile['port']),
            '--max-concurrent-requests', str(profile['parallel']), '--no-hf-cache', '--headless',
            '--hot-cache-max-size', '36GB', '--paged-ssd-cache-max-size', '48GB']


def model_settings(profile):
    model = {
        'model_alias': profile['alias'],
        'is_pinned': True,
        'trust_remote_code': True,
        'max_context_window': profile['context'],
        'max_tokens': profile['opencode']['output_tokens'],
        'temperature': 1.0,
        'top_p': 0.95,
        'top_k': 20,
        'qwen4_ple_ssd_offload': False,
        'dflash_enabled': profile['spec'] == 'dflash2',
        'mtp_enabled': profile['spec'] == 'draft-mtp',
    }
    if model['dflash_enabled']:
        model['dflash_draft_model'] = str(core.ROOT / 'models' / profile['draft_model'])
        model['dflash_draft_quant_enabled'] = True
        model['dflash_verify_mode'] = 'adaptive'
    if 'pi_default_reasoning' in profile:
        model.update(
            trust_remote_code=False,
            top_p=1.0,
            top_k=0,
            min_p=0.005,
            chat_template_kwargs={'reasoning_effort': profile['pi_default_reasoning']},
        )
        del model['qwen4_ple_ssd_offload']
    return model


def deployments(name, profile):
    models = [(name, profile)]
    if 'companion' in profile:
        companion = profile['companion']
        models.append((companion, core.load(companion, scope=companion)))
    return models


def settings(profile):
    models = {model_dir(p).name: model_settings(p)
              for _, p in deployments(model_dir(profile).name, profile)}
    return {'version': 4, 'models': models}


def artifacts(name, profile):
    return [artifact for model, p in deployments(name, profile)
            for artifact in core.model_artifacts(model, p)]


@contextmanager
def locked(profile):
    # One lock outside the venv serializes installs and runs across modes.
    path = lock_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('oMLX is already running or being installed') from exc
        yield lock


def active(profile):
    try:
        with lock_path(profile).open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def runtime_version(profile):
    path = executable(profile)
    if not os.access(path, os.X_OK):
        raise ValueError('oMLX runtime missing; run install first')
    # Transformers checks the imports in the pinned Qwen4 tokenizer, including
    # the XGrammar helper it may never call for ordinary chat.
    wheels = core.manifest('runtimes')[profile['runtime']]
    pins = dict(wheel['file'].split('-')[:2] for wheel in wheels)
    check = ('import json, sys; from importlib.metadata import version; '
             'from xgrammar import TokenizerInfo; '
             'print(json.dumps({name: version(name) for name in sys.argv[1:]}))')
    installed = subprocess.run([str(runtime(profile) / 'bin' / 'python'), '-c', check, *pins],
                               text=True, capture_output=True, timeout=30)
    if installed.returncode:
        raise ValueError('oMLX dependencies failed to load; run install\n' + installed.stderr.strip())
    if json.loads(installed.stdout.splitlines()[-1]) != pins:
        raise ValueError('oMLX wheel versions differ from the pin; run install')


def install(name, profile):
    require_mac()
    uv = shutil.which('uv') or '/usr/local/bin/uv'
    with locked(profile):
        wheels = core.manifest('runtimes')[profile['runtime']]
        archives = [str(core.fetch(core.ROOT / 'downloads', wheel)) for wheel in wheels]
        path = runtime(profile)
        if not (path / 'bin' / 'python').exists():
            subprocess.run([uv, 'venv', '--python', '3.12', str(path)], check=True)
        subprocess.run([uv, 'pip', 'install', '--python', str(path / 'bin' / 'python'),
                        *archives], check=True)
        runtime_version(profile)

        def fetch(artifact):
            print('Checking', artifact['file'], flush=True)
            return core.fetch(core.ROOT / 'models', artifact)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(fetch, artifacts(name, profile)))


def verify(name, profile):
    require_mac()
    runtime_version(profile)
    for artifact in core.manifest('runtimes')[profile['runtime']]:
        core.verify(core.ROOT / 'downloads' / artifact['file'], artifact)
    for artifact in artifacts(name, profile):
        core.verify(core.ROOT / 'models' / artifact['file'], artifact)
    if 'companion' in profile:
        target = model_dir(profile)
        weight_map = json.loads((target / 'model.safetensors.index.json').read_text())['weight_map']
        shards = {item.name for item in target.glob('*.safetensors')}
        if set(weight_map.values()) != shards or not any('mtp' in key for key in weight_map):
            raise ValueError('Nano shard index or MTP tensors are incomplete')


def check_launch_artifacts(name, profile):
    target = model_dir(profile)
    expected = set()
    for artifact in core.model_artifacts(name, profile):
        path = core.ROOT / 'models' / artifact['file']
        if not path.is_file() or path.stat().st_size != artifact['size']:
            raise ValueError(f'Missing or incomplete artifact: {path}; run install first')
        if path.parent == target:
            expected.add(path.name)
        if path.suffix == '.py':
            core.verify(path, artifact)
    if {path.name for path in target.iterdir() if path.is_file()} != expected:
        raise ValueError(f'Unexpected files in the pinned model directory: {target}')


def prepare_scan_root(base, models):
    """Expose only the configured checkpoints without copying their weights."""
    root = base / 'models'
    root.mkdir(exist_ok=True)
    expected = {model_dir(p).name: model_dir(p).resolve() for _, p in models}
    for entry in root.iterdir():
        if entry.name not in expected or not entry.is_symlink() or entry.resolve() != expected[entry.name]:
            raise ValueError(f'Unexpected model entry in scan root: {entry}')
    for name, target in expected.items():
        link = root / name
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)


def start(profile):
    require_mac()
    with locked(profile) as lock:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', profile['port']))
            except OSError as exc:
                raise ValueError(f"Port {profile['port']} is unavailable: {exc}") from exc
        runtime_version(profile)
        models = deployments(model_dir(profile).name, profile)
        for name, p in models:
            check_launch_artifacts(name, p)

        base = state(profile)
        base.mkdir(parents=True, exist_ok=True)
        if 'companion' in profile:
            prepare_scan_root(base, models)
        config = base / 'model_settings.json'
        config.write_text(json.dumps(settings(profile), indent=2) + '\n')
        print('oMLX state and logs:', base, flush=True)
        args = command(profile)
        env = dict(os.environ, HF_HUB_OFFLINE='1', HF_MODULES_CACHE=str(base / 'hf_modules'))
        os.set_inheritable(lock.fileno(), True)
        os.execve(args[0], args, env)
