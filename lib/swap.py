"""Optional exclusive llama-swap coordinator using backend-aware launchers."""
import fcntl
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import tarfile
import uuid

from . import cohere, core

CHAT_PROFILES = ('bolt35', 'swift15', 'bonsai25', 'gyros', 'qwen4', 'seppia')
PROFILES = (*CHAT_PROFILES, cohere.PROFILE)
UNIT = 'llama-local-swap.service'


def selected(profiles=None):
    names = tuple(PROFILES if profiles is None else profiles)
    if not names or len(set(names)) != len(names) or any(n not in PROFILES for n in names):
        raise ValueError('Select distinct supported swap profiles')
    return names


def directory():
    return core.ROOT / 'logs' / 'swap'


def state_path():
    return directory() / 'active.json'


def managed():
    """Read-only check, including startup and cleanup windows."""
    if state_path().exists():
        return True
    try:
        with (directory() / 'instance.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def guard(p):
    if (p['scope'] in core.PROFILES and os.environ.get('LLAMA_SWAP_MANAGED') != '1'
            and managed()):
        raise ValueError('Profile is reserved by llama-swap; use llama.py swap stop first')


def ports(port, backend_port, windows_backend_port=None):
    windows_backend_port = backend_port if windows_backend_port is None else windows_backend_port
    if (not all(1 <= n <= 65535 for n in (port, backend_port, windows_backend_port))
            or port in (backend_port, windows_backend_port)):
        raise ValueError('Public and backend ports must be distinct and within 1..65535')


def profile_port(p, backend_port, windows_backend_port=None):
    """Windows servers get their own backend port: under WSL mirrored networking a port
    just released by one side stays unbindable for the other for about a minute."""
    if p.get('platform') == 'windows' and windows_backend_port is not None:
        return windows_backend_port
    return backend_port


def config(port=1235, backend_port=1236, windows_backend_port=None, profiles=None, *, token=None):
    ports(port, backend_port, windows_backend_port)
    names = selected(profiles)
    launcher = [sys.executable, str(core.ROOT / 'llama.py')]
    models = {}
    for name in names:
        if name == cohere.PROFILE:
            container = cohere.container_name(token)
            models[name] = {
                'cmd': shlex.join(cohere.command(container, backend_port)),
                'cmdStop': shlex.join(launcher + ['swap', '_stop-cohere', '--container', container]),
                'proxy': f'http://127.0.0.1:{backend_port}',
                'checkEndpoint': '/health',
                'capabilities': {'in': ['audio'], 'out': ['text']},
            }
            continue
        p = core.load(name)
        number = profile_port(p, backend_port, windows_backend_port)
        models[p['alias']] = {
            'cmd': shlex.join(launcher + ['start', name, '--port', str(number)]),
            'cmdStop': shlex.join(launcher + ['stop', name]),
            'env': ['LLAMA_SWAP_MANAGED=1', 'LLAMA_SCOPE=' + name],
            'proxy': f'http://127.0.0.1:{number}',
            'checkEndpoint': '/health',
        }
    # JSON is valid YAML, so generation needs no extra YAML dependency.
    return json.dumps({
        'healthCheckTimeout': 960 if 'gyros' in names else 300,
        'unloadTimeout': 90 if 'gyros' in names else 40,
        'globalTTL': 0,
        'sendLoadingState': False,
        'models': models,
        'groups': {'local': {'members': list(models), 'swap': True, 'exclusive': True}},
    }, indent=2) + '\n'


def artifact():
    return json.loads((core.ROOT / 'manifests' / 'llama-swap.json').read_text())


def binary():
    return core.ROOT / 'runtimes' / ('llama-swap-' + artifact()['version']) / 'llama-swap'


def install():
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'amd64'):
        raise ValueError('The pinned llama-swap archive supports Linux x86_64 only')
    archive = core.fetch(core.ROOT / 'downloads', artifact())
    target = binary()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name in ('llama-swap', './llama-swap')]
        if len(members) != 1 or not members[0].isfile():
            raise ValueError('Expected one regular llama-swap binary in archive')
        with tar.extractfile(members[0]) as source:
            data = source.read()
    temporary = target.with_suffix('.part')
    temporary.write_bytes(data)
    temporary.chmod(0o755)
    temporary.replace(target)
    print('Installed:', target)


def unit_state(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'],
                            capture_output=True, text=True, timeout=10)
    if result.returncode and 'not found' not in result.stderr and 'could not be found' not in result.stderr:
        raise ValueError('Cannot query user systemd manager: ' + result.stderr.strip())
    return result.stdout.strip() or 'inactive'


def service_state():
    return unit_state(UNIT)


def preflight(port, backend_port, windows_backend_port=None, profiles=None):
    ports(port, backend_port, windows_backend_port)
    for number in sorted({port, backend_port, windows_backend_port} - {None}):
        with socket.socket() as sock:
            sock.settimeout(2)
            if sock.connect_ex(('127.0.0.1', number)) == 0:
                raise ValueError(f'Port {number} occupied; stop its owner first')
    # Fixed scopes and backend port intentionally serialize these profiles.
    for name in selected(profiles):
        if name == cohere.PROFILE:
            cohere.preflight()
            continue
        p = core.load(name)
        p['port'] = profile_port(p, backend_port, windows_backend_port)
        p['scope'] = name
        core.preflight(p)


def start(port=1235, backend_port=1236, windows_backend_port=None, profiles=None):
    if managed() or service_state() not in ('inactive', 'failed'):
        raise ValueError('llama-swap already active or cleanup pending')
    if not os.access(binary(), os.X_OK):
        raise ValueError('llama-swap missing; run llama.py swap install first')
    names = selected(profiles)
    preflight(port, backend_port, windows_backend_port, profiles)
    token = uuid.uuid4().hex
    run_dir = directory() / token
    run_dir.mkdir(parents=True)
    (run_dir / 'config.yaml').write_text(config(
        port, backend_port, windows_backend_port, names, token=token))
    launcher = [sys.executable, str(core.ROOT / 'llama.py'), 'swap']
    cleanup_cmd = shlex.join(launcher + ['_cleanup', '--token', token])
    # Transient services inherit the manager environment, not the caller's.
    profile_env = []
    for name in names:
        if name == cohere.PROFILE:
            continue
        prefix = core.PROFILES[name][0]
        for key in core.FIELDS:
            variable = prefix + '_' + ('SPEC_TYPE' if key == 'spec' else key.upper())
            if variable in os.environ:
                profile_env.append('--setenv=' + variable + '=' + os.environ[variable])
    subprocess.run([
        'systemd-run', '--user', '--unit=' + UNIT, '--collect', '--service-type=exec',
        '-p', 'TimeoutStopSec=120', '-p', 'KillMode=control-group',
        '-p', 'ExecStopPost=' + cleanup_cmd,
        '-p', 'StandardOutput=append:' + str(run_dir / 'coordinator.log'),
        '-p', 'StandardError=inherit',
    ] + profile_env + launcher + ['_serve', '--token', token, '--run-dir', str(run_dir),
                    '--port', str(port), '--backend-port', str(backend_port)]
      + ([] if windows_backend_port is None else ['--windows-backend-port', str(windows_backend_port)])
      + ([] if profiles is None else ['--profiles', *names]), check=True)
    print('llama-swap starting:', f'http://127.0.0.1:{port}/v1')
    print('Coordinator log:', run_dir / 'coordinator.log')


def serve(token, run_dir, port, backend_port, windows_backend_port=None, profiles=None):
    """Private service entrypoint; ExecStopPost also handles abrupt termination."""
    directory().mkdir(parents=True, exist_ok=True)
    with (directory() / 'instance.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another llama-swap coordinator owns the lock') from None
        if state_path().exists():
            raise ValueError('Previous llama-swap cleanup is pending')
        os.environ['LLAMA_SWAP_MANAGED'] = '1'
        preflight(port, backend_port, windows_backend_port, profiles)
        names = selected(profiles)
        state = {'token': token, 'port': port, 'backend_port': backend_port,
                 'windows_backend_port': windows_backend_port, 'run_dir': str(run_dir),
                 'profiles': list(names)}
        if cohere.PROFILE in names:
            state['cohere_container'] = cohere.container_name(token)
        temporary = Path(run_dir) / 'active.json'
        temporary.write_text(json.dumps(state) + '\n')
        temporary.replace(state_path())
        env = dict(os.environ)
        # WSL exposes nvidia-smi outside the user systemd manager's default PATH.
        wsl_tools = '/usr/lib/wsl/lib'
        search_path = env.get('PATH', os.defpath).split(os.pathsep)
        if Path(wsl_tools).is_dir() and wsl_tools not in search_path:
            env['PATH'] = os.pathsep.join(search_path + [wsl_tools])
        try:
            core.wait_port(port)
            subprocess.run([str(binary()), '-config', str(Path(run_dir) / 'config.yaml'),
                            '-listen', f'127.0.0.1:{port}'], check=True, env=env)
        finally:
            cleanup(token)


def cleanup(token):
    """Only an instance that passed preflight may stop the reserved scopes."""
    try:
        state = json.loads(state_path().read_text())
    except FileNotFoundError:
        return
    if state['token'] != token:
        return
    errors = []
    if 'cohere_container' in state:
        try:
            cohere.stop(state['cohere_container'])
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(cohere.PROFILE + ': ' + str(exc))
    for name in selected(state.get('profiles')):
        if name == cohere.PROFILE:
            continue
        try:
            # is-active alone misses a scope still deactivating during a swap.
            if unit_state(name + '.scope') not in ('inactive', 'failed'):
                if name == 'gyros':
                    from . import strata
                    strata.stop(core.load(name))
                else:
                    subprocess.run(['systemctl', '--user', 'stop', name + '.scope'], check=True, timeout=40)
                core.wait_windows_exit(core.load(name))
            elif name == 'gyros':
                from . import strata
                strata.stop(core.load(name))
            elif name == 'seppia':
                core.wait_windows_exit(core.load(name))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            errors.append(name + ': ' + str(exc))
    if errors:
        raise ValueError('Owned scope cleanup failed: ' + '; '.join(errors))
    state_path().unlink(missing_ok=True)


def stop():
    token = json.loads(state_path().read_text())['token'] if state_path().exists() else None
    if service_state() != 'inactive':
        subprocess.run(['systemctl', '--user', 'stop', UNIT], check=True, timeout=130)
    # Retry a previous failed ExecStopPost only after the service has stopped.
    if token is not None:
        cleanup(token)
    print('llama-swap stopped')


def status():
    print('llama-swap:', service_state())
    names = PROFILES
    cohere_container = None
    if state_path().exists():
        raw_state = state_path().read_text()
        print(raw_state.strip())
        state = json.loads(raw_state)
        names = selected(state.get('profiles'))
        cohere_container = state.get('cohere_container')
        if cohere_container and cohere.PROFILE not in names:
            names += (cohere.PROFILE,)
    for name in names:
        if name == cohere.PROFILE:
            active = cohere_container and cohere.owned_container(cohere_container)
        else:
            active = core.scope_active({'scope': name})
        print(name, 'active' if active else 'inactive')
