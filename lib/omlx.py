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
    return [str(executable(profile)), 'serve', '--model-dir', str(model_dir(profile).parent),
            '--base-path', str(state(profile)), '--host', '127.0.0.1', '--port', str(profile['port']),
            '--max-concurrent-requests', str(profile['parallel']), '--no-hf-cache', '--headless',
            '--hot-cache-max-size', '36GB', '--paged-ssd-cache-max-size', '48GB']


def settings(profile):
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
    return {'version': 4, 'models': {model_dir(profile).name: model}}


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
            list(pool.map(fetch, core.model_artifacts(name, profile)))


def verify(name, profile):
    require_mac()
    runtime_version(profile)
    for artifact in core.manifest('runtimes')[profile['runtime']]:
        core.verify(core.ROOT / 'downloads' / artifact['file'], artifact)
    for artifact in core.model_artifacts(name, profile):
        core.verify(core.ROOT / 'models' / artifact['file'], artifact)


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
        target = model_dir(profile)
        name = target.name
        artifacts = core.model_artifacts(name, profile)
        expected = set()
        for artifact in artifacts:
            path = core.ROOT / 'models' / artifact['file']
            if not path.is_file() or path.stat().st_size != artifact['size']:
                raise ValueError(f'Missing or incomplete artifact: {path}; run install first')
            if path.parent == target:
                expected.add(path.name)
            # Transformers executes the snapshot's Python code while loading.
            if path.suffix == '.py':
                core.verify(path, artifact)
        if {path.name for path in target.iterdir() if path.is_file()} != expected:
            raise ValueError(f'Unexpected files in the pinned model directory: {target}')

        base = state(profile)
        base.mkdir(parents=True, exist_ok=True)
        config = base / 'model_settings.json'
        config.write_text(json.dumps(settings(profile), indent=2) + '\n')
        print('oMLX state and logs:', base, flush=True)
        args = command(profile)
        env = dict(os.environ, HF_HUB_OFFLINE='1', HF_MODULES_CACHE=str(base / 'hf_modules'))
        os.set_inheritable(lock.fileno(), True)
        os.execve(args[0], args, env)
