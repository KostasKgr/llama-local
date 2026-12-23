"""Pinned local inference installation and managed server lifecycle."""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import socket
import subprocess
import tarfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
# Windows-platform profiles keep runtimes, models and downloads on NTFS so the
# Windows server never loads multi-GB files through the WSL file share.
WINDOWS_ROOT = r'C:\AI\llama-local'
PROFILES = {'swift15': ('SWIFT', 'draft-mtp'),
            'bolt35': ('BOLT35', 'draft-dflash'),
            'bonsai25': ('BONSAI25', 'draft-mtp'),
            'qwen4': ('QWEN4', 'draft-mtp'),
            'qwen4-mlx': ('QWEN4_MLX', 'dflash2'),
            'qwen4-nano-mlx': ('QWEN4_NANO_MLX', 'draft-mtp'),
            'qwen4-cyber': ('QWEN4_CYBER', 'none'),
            'seppia': ('SEPPIA', 'dflash2'),
            'gyros': ('GYROS', 'dflash2')}
def boolean(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ('1', 'true', 'yes', 'on'):
        return True
    if str(value).lower() in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('Boolean setting must be true/false or 1/0')


FIELDS = {'kv_unified': boolean, 'parallel': int, 'ctx_checkpoints': int, 'context': int, 'batch': int, 'ubatch': int, 'draft_max': int, 'port': int,
          'cache_k': str, 'cache_v': str, 'load_mode': str, 'spec': str, 'pack': str}


def load(name, overrides=None, *, scope=None):
    if name not in PROFILES:
        raise ValueError('Unknown profile')
    p = json.loads((ROOT / 'profiles' / f'{name}.json').read_text())
    scope = os.environ.get('LLAMA_SCOPE', name) if scope is None else scope
    if scope != name and not (scope.startswith(name + '-trial-') and all(c.isalnum() or c == '-' for c in scope)):
        raise ValueError('Invalid owned scope name')
    p['scope'] = scope
    prefix, supported_spec = PROFILES[name]
    for key, cast in FIELDS.items():
        env_key = 'SPEC_TYPE' if key == 'spec' else key.upper()
        if f'{prefix}_{env_key}' in os.environ:
            p[key] = cast(os.environ[f'{prefix}_{env_key}'])
    p.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if p.get('backend') == 'omlx':
        from . import omlx
        omlx.validate(p)
        return p
    if p.get('backend') == 'strata':
        from . import strata
        strata.validate(p)
        return p
    if p.get('backend') == 'seppia':
        unsupported = p.keys() & (FIELDS.keys() - {'context', 'port', 'spec'})
        if unsupported:
            raise ValueError('Unsupported Seppia settings: ' + ', '.join(sorted(unsupported)))
        if p['platform'] != 'windows' or p['spec'] != supported_spec:
            raise ValueError('The Seppia profile requires Windows and DFlash2')
        if p['context'] < 16 or not 1 <= p['port'] <= 65535:
            raise ValueError('Invalid Seppia context or port')
        return p
    if 'pack' in p:
        raise ValueError('pack is a Strata-only setting')
    p.setdefault('parallel', 1)
    p.setdefault('kv_unified', False)
    p.setdefault('ctx_checkpoints', 2)
    if type(p['kv_unified']) is not bool:
        raise ValueError('kv_unified must be a boolean')
    if (type(p['parallel']) is not int or p['parallel'] <= 0
            or (not p['kv_unified'] and p['context'] % p['parallel'])):
        raise ValueError('Parallel slots must be positive and divide total context')
    if type(p['ctx_checkpoints']) is not int or p['ctx_checkpoints'] < 0:
        raise ValueError('Context checkpoints must be zero or positive')
    if any(p[k] <= 0 for k in ('context', 'batch', 'ubatch', 'draft_max')):
        raise ValueError('Context, batch, microbatch and draft maximum must be positive')
    if p['ubatch'] > p['batch'] or not 1 <= p['port'] <= 65535:
        raise ValueError('Invalid microbatch or port')
    if p['spec'] not in ('none', supported_spec):
        raise ValueError('Unsupported speculation for this profile')
    if p.setdefault('platform', 'linux') not in ('linux', 'windows'):
        raise ValueError('Unsupported platform')
    if p['load_mode'] not in ('auto', 'dio', 'mmap', 'mlock'):
        raise ValueError('Unsupported load mode')
    if any(p[k] not in ('f16', 'f32', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1', 'iq4_nl') for k in ('cache_k', 'cache_v')):
        raise ValueError('Unsupported KV format')
    if name == 'qwen4':
        lora = os.environ.get('QWEN4_LORA')
        if lora is None:
            lora = load_env_file().get('QWEN4_LORA', '')
        if lora:
            path = PureWindowsPath(lora)
            if (path.anchor or '..' in path.parts or path.suffix.lower() != '.gguf'
                    or any(char in lora for char in '\\,:')):
                raise ValueError('QWEN4_LORA must be a single .gguf path relative to the models directory')
            p['lora'] = lora
    return p


def load_env_file(path=None):
    path = Path(path) if path is not None else ROOT / '.env'
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, value = line.partition('=')
        values[key.strip()] = value.strip()
    return values


def windows_root():
    value = load_env_file().get('LLAMA_WINDOWS_ROOT', '').strip() or WINDOWS_ROOT
    if len(value) < 3 or not value[0].isalpha() or value[1:3] != ':\\':
        raise ValueError('LLAMA_WINDOWS_ROOT must be an absolute Windows path such as C:\\AI\\llama-local')
    return value.rstrip('\\')


def wsl_path(path):
    """C:\\a\\b -> /mnt/c/a/b, the default WSL automount location."""
    return Path('/mnt', path[0].lower(), *[part for part in path[3:].split('\\') if part])


def artifact_root(p):
    """Where a profile's models, downloads and runtimes live, as a WSL path."""
    if p.get('backend') == 'strata':
        from . import strata
        return strata.root()
    return wsl_path(windows_root()) if p.get('platform') == 'windows' else ROOT


def server_path(p):
    if p.get('backend') == 'strata':
        from . import strata
        return strata.engine()
    if p.get('backend') == 'seppia':
        name = 'bin/seppia.exe'
    else:
        name = 'llama-server.exe' if p.get('platform') == 'windows' else 'llama-server'
    return artifact_root(p) / 'runtimes' / p['runtime'] / name


def model_arg(p, relative):
    """Model path as the server process sees it."""
    if p.get('backend') == 'strata':
        from . import strata
        return strata.win(strata.root() / 'models' / relative)
    if p.get('platform') == 'windows':
        return windows_root() + '\\models\\' + relative.replace('/', '\\')
    return str(ROOT / 'models' / relative)


def resolve_base_url(profile, env_key, env_values=None):
    value = (env_values if env_values is not None else load_env_file()).get(env_key, '').strip()
    if not value:
        return f'http://127.0.0.1:{profile["port"]}/v1'
    value = value.rstrip('/')
    if not (value.startswith('http://') or value.startswith('https://')):
        raise ValueError(f'{env_key} must be an absolute http(s) URL')
    return value


def command(p):
    if p.get('backend') == 'omlx':
        from . import omlx
        return omlx.command(p)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.command(p)
    server = server_path(p)
    if p.get('backend') == 'seppia':
        sampling = p['sampling']
        return [str(server), 'serve', model_arg(p, p['model']), '--host', '127.0.0.1',
                '--port', str(p['port']), '--model-id', p['alias'], '--ctx', str(p['context']),
                '--quant', f"kv={p['kv']},vision={p['vision_quant']}", '--kv-grow', 'on',
                '--embed-host', '--drafter', p['spec'], '--drafter-path', model_arg(p, p['draft']),
                '--vision', model_arg(p, p['mmproj']), '--temperature', str(sampling['temperature']),
                '--top-p', str(sampling['top_p']), '--top-k', str(sampling['top_k']),
                '--min-p', str(sampling['min_p']), '--presence-penalty', str(sampling['presence_penalty']),
                '--repeat-penalty', str(sampling['repeat_penalty'])]
    # Retain displaced prompt states; profiles can raise the default MiB limit.
    args = [str(server), '-m', model_arg(p, p['model']), '--load-mode', p['load_mode'],
            '-ngl', '999', '-fa', 'on', '-c', str(p['context']), '-np', str(p.get('parallel', 1)),
            '-b', str(p['batch']), '-ub', str(p['ubatch']), '--ctx-checkpoints', str(p['ctx_checkpoints']),
            '--cache-ram', str(p.get('cache_ram', 2048)),
            '--cache-type-k', p['cache_k'], '--cache-type-v', p['cache_v'], '--spec-type', p['spec'],
            '--host', '127.0.0.1', '--port', str(p['port']), '--jinja', '--alias', p['alias'],
            '--metrics', '--perf', '--log-verbosity', '4']
    if p.get('kv_unified', False):
        args += ['--kv-unified']
    if p['fit_off']:
        args += ['--fit', 'off']
    if p.get('mmproj'):
        args += ['--mmproj', model_arg(p, p['mmproj'])]
        if not p.get('mmproj_offload', True):
            args += ['--no-mmproj-offload']
    if p.get('lora'):
        args += ['--lora', model_arg(p, p['lora'])]
    for key, flag in [('lazy_mode', '--lazy-mode'), ('tensor_override', '--override-tensor'),
                      ('reasoning_effort', '--reasoning-effort')]:
        if key in p:
            args += [flag, p[key]]
    if 'sampling' in p:
        sampling = p['sampling']
        args += ['--temp', str(sampling['temperature']), '--top-k', str(sampling['top_k']),
                 '--repeat-penalty', str(sampling['repeat_penalty'])]
        for key, flag in [('top_p', '--top-p'), ('min_p', '--min-p'),
                          ('presence_penalty', '--presence-penalty'), ('repeat_last_n', '--repeat-last-n')]:
            if key in sampling:
                args += [flag, str(sampling[key])]
    if p['spec'] != 'none':
        args += ['--spec-draft-n-max', str(p['draft_max'])]
        for key, flag in [('draft_min', '--spec-draft-n-min'), ('draft_p_min', '--spec-draft-p-min'),
                          ('draft_cache_k', '--cache-type-k-draft'), ('draft_cache_v', '--cache-type-v-draft')]:
            if key in p:
                args += [flag, str(p[key])]
        if p['spec'] == 'draft-dflash':
            args += ['-md', model_arg(p, p['draft']), '-ngld', '999']
    return args


def scope_active(p):
    if p.get('backend') == 'omlx':
        from . import omlx
        return omlx.active(p)
    return subprocess.run(['systemctl', '--user', 'is-active', p['scope'] + '.scope'],
                          capture_output=True, timeout=10).returncode == 0


def preflight(p):
    from . import swap
    swap.guard(p)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.preflight(p)
    args = command(p)
    if not os.access(args[0], os.X_OK):
        raise ValueError('Runtime missing; run install first')
    files = [p['model']]
    if p.get('mmproj'):
        files.append(p['mmproj'])
    if p['spec'] == 'draft-dflash':
        files += [p['draft']]
    # Split target models need all adjacent shards even without speculation.
    if p.get('backend') == 'seppia':
        files = [a['file'] for a in model_artifacts('seppia', p)]
    elif '-of-' in Path(p['model']).name:
        profile = p['scope'].split('-trial-', 1)[0]
        files += [a['file'] for a in manifest('models')[profile]
                  if '-of-' in a['file'] and Path(a['file']).parent == Path(p['model']).parent]
    if any(not (artifact_root(p) / 'models' / f).is_file() for f in files):
        raise ValueError('Model artifact missing; run install first')
    if p.get('lora') and not (artifact_root(p) / 'models' / p['lora']).is_file():
        raise ValueError(f"Configured LoRA file missing: {p['lora']}")
    with socket.socket() as sock:
        sock.settimeout(2)
        if sock.connect_ex(('127.0.0.1', p['port'])) == 0:
            raise ValueError(f"Port {p['port']} occupied; stop its owner first")
    if scope_active(p):
        raise ValueError('Profile scope already active')


def powershell_exe():
    # User systemd services (llama-swap) do not inherit the Windows PATH entries.
    return shutil.which('powershell.exe') or '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'


def powershell(script):
    return subprocess.run([powershell_exe(), '-NoProfile', '-NonInteractive', '-Command', script],
                          capture_output=True, text=True, timeout=30).stdout.strip()


def windows_port_free(port):
    """Whether Windows itself can bind the port; WSL mirrored networking keeps a port
    released by a Linux listener unbindable on Windows for about a minute."""
    script = (f"$l=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,{int(port)});"
              "try{$l.Start();$l.Stop();'free'}catch{'busy'}")
    return powershell(script) == 'free'


def linux_port_free(port):
    """Whether a Linux listener can bind the port (the reverse mirrored-networking delay
    applies after a Windows listener releases it)."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
        except OSError:
            return False
    return True


def wait_port(port, free=None, timeout=150):
    free = free or linux_port_free
    deadline = time.monotonic() + timeout
    while not free(port):
        if time.monotonic() > deadline:
            side = 'Windows' if free is windows_port_free else 'Linux'
            raise ValueError(f'{side} cannot bind port {port}; stop its owner first')
        time.sleep(3)


def start(p):
    if p.get('backend') == 'omlx':
        from . import omlx
        return omlx.start(p)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.start(p)
    # llama-swap starts the next model when the last one's scope exits, while its Windows
    # server may still hold the shared port and VRAM. Manual starts still refuse at once.
    if os.environ.get('LLAMA_SWAP_MANAGED') == '1':
        wait_windows_exit(p, any_runtime=True)
    preflight(p)
    env = dict(os.environ)
    if p.get('platform') == 'windows':
        wait_port(p['port'], windows_port_free)
        # Run the server from its NTFS directory rather than a WSL (UNC) working directory.
        os.chdir(server_path(p).parent)
    else:
        wait_port(p['port'])
        env['LD_LIBRARY_PATH'] = str(ROOT / 'runtimes' / p['runtime']) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    profile = p['scope'].split('-trial-', 1)[0]
    log_dir = ROOT / 'logs' / profile / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    log_dir.mkdir(parents=True, exist_ok=False)
    args = ['systemd-run', '--user', '--scope', '--unit=' + p['scope'], '--collect',
            '-p', 'MemoryHigh=8G', '-p', 'MemoryMax=9G', '-p', 'MemorySwapMax=0',
            'bash', '-c', 'set -o pipefail; log=$1; shift; "$@" 2>&1 | tee -- "$log"',
            'llama-log', str(log_dir / 'server.log')] + command(p)
    print('Server log:', log_dir / 'server.log', flush=True)
    print(json.dumps(p, indent=2), flush=True)
    os.execvpe(args[0], args, env)


def windows_server_running(p, any_runtime=False):
    """Whether a server from this profile's runtime directory, or any runtime of this
    install, is still running; other llama-server.exe processes (for example other
    installs) are never matched."""
    if p.get('backend') == 'strata':
        from . import strata
        return strata.running(p)
    runtime = windows_root() + '\\runtimes\\' + ('' if any_runtime else p['runtime'] + '\\')
    process = 'seppia' if p.get('backend') == 'seppia' else 'llama-server'
    names = 'llama-server,seppia' if any_runtime else process
    runtime = runtime.replace("'", "''")
    script = (f"@(Get-Process {names} -ErrorAction SilentlyContinue | Where-Object {{ $_.Path -and "
              f"$_.Path.StartsWith('{runtime}', [StringComparison]::OrdinalIgnoreCase) }}).Count")
    return powershell(script) not in ('', '0')


def stop(p):
    if p.get('backend') == 'omlx':
        raise ValueError('Stop foreground oMLX with Ctrl-C in its serving terminal')
    from . import swap
    swap.guard(p)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.stop(p)
    subprocess.run(['systemctl', '--user', 'stop', p['scope'] + '.scope'], check=True, timeout=30)
    wait_windows_exit(p)


def wait_windows_exit(p, timeout=30, any_runtime=False):
    """A scope stop signals the WSL side, which terminates the Windows process
    asynchronously; wait so the next model does not load into still-held VRAM."""
    if p.get('platform') != 'windows':
        return
    deadline = time.monotonic() + timeout
    while windows_server_running(p, any_runtime):
        if time.monotonic() > deadline:
            raise ValueError('Windows server still running after stop')
        time.sleep(0.5)


def manifest(kind):
    return json.loads((ROOT / 'manifests' / f'{kind}.json').read_text())


def model_artifacts(name, profile):
    models = manifest('models')
    shared = models[profile['shared_models']] if 'shared_models' in profile else []
    return shared + models[name]


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, artifact):
    if 'size' in artifact and path.stat().st_size != artifact['size']:
        raise ValueError(f'Size mismatch: {path}')
    if sha256(path) != artifact['sha256']:
        raise ValueError(f'SHA256 mismatch: {path}')


def fetch(base, artifact, *, verifier=None):
    check = verifier or verify
    path = base / artifact['file']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_name(path.name + '.part')
        subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', str(part), artifact['url']], check=True)
        check(part, artifact)
        part.replace(path)
    else:
        check(path, artifact)
    return path


def install(name):
    p = load(name)
    if p.get('backend') == 'omlx':
        from . import omlx
        return omlx.install(name, p)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.install()
    root = artifact_root(p)
    for a in model_artifacts(name, p):
        fetch(root / 'models', a)
    archives = [fetch(root / 'downloads', a) for a in manifest('runtimes')[p['runtime']]]
    runtime = root / 'runtimes' / p['runtime']
    runtime.mkdir(parents=True, exist_ok=True)
    if p.get('platform') == 'windows':
        install_windows(p, archives, runtime)
        return
    for path in archives:
        with tarfile.open(path) as archive:
            # Prism archives include a harmless root-directory entry before the single top-level folder.
            members = [m for m in archive.getmembers() if m.name not in ('.', './')]
            tops = {m.name.split('/')[0] for m in members}
            if len(tops) != 1 or any(m.name.startswith('/') or '..' in Path(m.name).parts for m in members):
                raise ValueError('Unexpected archive structure')
            for m in members:
                m.name = m.name.partition('/')[2]
            archive.extractall(runtime, members=[m for m in members if m.name], filter='data')
    env = dict(os.environ, LD_LIBRARY_PATH=str(runtime))
    info = {'profile': name, 'runtime': p['runtime'], 'server_sha256': hashlib.sha256((runtime / 'llama-server').read_bytes()).hexdigest()}
    for key, flag in [('version', '--version'), ('devices', '--list-devices')]:
        info[key] = subprocess.check_output([str(runtime / 'llama-server'), flag], env=env, stderr=subprocess.STDOUT, text=True)
    cuda_libraries = [runtime / f'libcudart.so.{major}' for major in (12, 13)
                      if (runtime / f'libcudart.so.{major}').is_file()]
    if len(cuda_libraries) != 1:
        raise ValueError('Expected exactly one bundled CUDA 12 or 13 runtime library')
    cuda = ctypes.CDLL(str(cuda_libraries[0]))
    version = ctypes.c_int()
    if cuda.cudaRuntimeGetVersion(ctypes.byref(version)) != 0:
        raise ValueError('Unable to query bundled CUDA runtime')
    info['cuda_runtime_version'] = version.value
    (runtime / 'installation.json').write_text(json.dumps(info, indent=2) + '\n')


def install_windows(p, archives, runtime):
    """Extract Windows releases and record the bundled executable and CUDA runtime."""
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if any(n.startswith(('/', '\\')) or ':' in n or '..' in Path(n.replace('\\', '/')).parts for n in names):
                raise ValueError('Unexpected archive structure')
            archive.extractall(runtime)
    server = server_path(p)
    info = {'profile': p['scope'].split('-trial-', 1)[0], 'runtime': p['runtime'], 'platform': 'windows',
            'server_sha256': sha256(server)}
    info['version'] = subprocess.check_output(
        [str(server), '--version'], cwd=server.parent, stderr=subprocess.STDOUT, text=True)
    if p.get('backend') != 'seppia':
        info['devices'] = subprocess.check_output(
            [str(server), '--list-devices'], cwd=server.parent, stderr=subprocess.STDOUT, text=True)
    cuda = [major for major in (12, 13) if (server.parent / f'cudart64_{major}.dll').is_file()]
    if len(cuda) != 1:
        raise ValueError('Expected exactly one bundled CUDA 12 or 13 runtime library')
    info['cuda_runtime_major'] = cuda[0]
    (runtime / 'installation.json').write_text(json.dumps(info, indent=2) + '\n')


def snapshot(name):
    p = load(name)
    if p.get('backend') == 'strata':
        from . import strata
        return strata.snapshot(p)
    server = server_path(p)
    return {'profile': p, 'command': command(p), 'model_artifacts': model_artifacts(name, p),
            'runtime_artifacts': manifest('runtimes')[p['runtime']],
            'server_sha256': sha256(server)}
