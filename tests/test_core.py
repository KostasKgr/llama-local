import json
import io
from pathlib import Path
import socket
import subprocess
import tempfile
import tarfile
import zipfile
import unittest
from unittest.mock import patch
from lib import core


class CoreTests(unittest.TestCase):
    def check_install_archive(self, major):
        class Cuda:
            def cudaRuntimeGetVersion(self, version):
                version._obj.value = major * 1000 + 80
                return 0
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'runtime.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                directory = tarfile.TarInfo('.')
                directory.type = tarfile.DIRTYPE
                tar.addfile(directory)
                server = tarfile.TarInfo('runtime/llama-server')
                server.size = 6
                tar.addfile(server, io.BytesIO(b'server'))
                library = tarfile.TarInfo(f'runtime/libcudart.so.{major}')
                library.size = 4
                tar.addfile(library, io.BytesIO(b'cuda'))
            p = {'runtime': 'prism-test'}
            with patch.object(core, 'ROOT', root), patch.object(core, 'load', return_value=p), \
                    patch.object(core, 'manifest', side_effect=[{'test': []}, {'prism-test': [{}]}]), \
                    patch.object(core, 'fetch', return_value=archive), \
                    patch('lib.core.subprocess.check_output', return_value='test'), \
                    patch('lib.core.ctypes.CDLL', return_value=Cuda()) as cdll:
                core.install('test')
            cdll.assert_called_once_with(str(root / f'runtimes/prism-test/libcudart.so.{major}'))
            self.assertEqual((root / 'runtimes/prism-test/llama-server').read_bytes(), b'server')
            info = json.loads((root / 'runtimes/prism-test/installation.json').read_text())
            self.assertEqual(info['cuda_runtime_version'], major * 1000 + 80)

    def test_install_archive_with_root_directory_entry(self):
        self.check_install_archive(12)

    def test_install_cuda13(self):
        self.check_install_archive(13)

    def test_bolt_dflash_and_disable(self):
        p = core.load('bolt35')
        args = core.command(p)
        self.assertIn('win-b12110-cuda13.4', args[0])
        for flag, value in {'-c': '65536', '--spec-type': 'draft-dflash',
                            '--spec-draft-n-max': '7', '-ngld': '999',
                            '--temp': '1.0', '--top-p': '0.95', '--top-k': '0'}.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(args[args.index('-md') + 1], core.model_arg(p, p['draft']))
        args = core.command(core.load('bolt35', {'spec': 'none'}))
        for flag in ('-md', '-ngld', '--spec-draft-n-max'):
            self.assertNotIn(flag, args)
        with patch.dict('os.environ', {'BOLT35_CONTEXT': '32768', 'QWEN_CONTEXT': '16384'}):
            self.assertEqual(core.load('bolt35')['context'], 32768)

    def test_bolt_preflight_independent_artifacts(self):
        p = core.load('bolt35')
        models = core.artifact_root(p) / 'models'
        available = {models / p[k] for k in ('model', 'draft')}
        with patch('lib.swap.guard'), patch('lib.core.os.access', return_value=True), \
                patch.object(Path, 'is_file', autospec=True, side_effect=lambda path: path in available), \
                patch('lib.core.socket.socket') as sock, patch.object(core, 'scope_active', return_value=False):
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            core.preflight(p)
            for key in ('model', 'draft'):
                path = models / p[key]
                available.remove(path)
                with self.assertRaisesRegex(ValueError, 'artifact missing'):
                    core.preflight(p)
                available.add(path)
            available.remove(models / p['draft'])
            core.preflight(core.load('bolt35', {'spec': 'none'}))

    def test_bonsai_uses_embedded_mtp_and_respects_context_override(self):
        profile = core.load('bonsai25')
        args = core.command(profile)
        self.assertEqual(profile['platform'], 'windows')
        self.assertIn('win-prism-b12178-03ec600-cuda13.3', args[0])
        for flag, value in {'-np': '1', '--spec-type': 'draft-mtp', '--spec-draft-n-max': '3',
                            '--spec-draft-p-min': '0.1', '--min-p': '0.0'}.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn('-md', args)
        with patch.dict('os.environ', {'BONSAI25_CONTEXT': '196608'}):
            plain = core.command(core.load('bonsai25', {'spec': 'none'}))
        self.assertEqual(plain[plain.index('-c') + 1], '196608')
        self.assertNotIn('--spec-draft-n-max', plain)
        self.assertNotIn('--spec-draft-p-min', plain)

    def test_qwen4_128k_thinking_vision_and_mtp_command(self):
        profile = core.load('qwen4')
        args = core.command(profile)
        expected = {
            '-c': '131072', '-np': '1', '--ctx-checkpoints': '20', '--cache-ram': '10240',
            '--reasoning-effort': 'high', '--spec-type': 'draft-mtp', '--spec-draft-n-max': '2',
            '--cache-type-k-draft': 'q8_0', '--cache-type-v-draft': 'q8_0', '--lazy-mode': 'on',
            '--override-tensor': 'per_layer_token_embd=CPU', '--mmproj': core.model_arg(profile, profile['mmproj']),
        }
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn('--no-mmproj-offload', args)
        self.assertNotIn('--kv-unified', args)
        self.assertNotIn('-md', args)

    def test_qwen4_cyber_changes_only_the_model_and_speculation(self):
        stock, cyber = core.load('qwen4'), core.load('qwen4-cyber')
        changed = {'model', 'spec', 'alias', 'opencode', 'scope', 'draft_cache_k', 'draft_cache_v', 'lora'}
        self.assertEqual({k: v for k, v in stock.items() if k not in changed},
                         {k: v for k, v in cyber.items() if k not in changed})
        # The projector is byte-for-byte the one qwen4 pins, so both pins must move together.
        pin = [a for a in core.manifest('models')['qwen4'] if a['file'] == stock['mmproj']]
        self.assertEqual([a for a in core.manifest('models')['qwen4-cyber'] if a['file'] == cyber['mmproj']], pin)
        args = core.command(cyber)
        self.assertEqual(args[args.index('--spec-type') + 1], 'none')
        for flag in ('--lora', '--spec-draft-n-max', '--cache-type-k-draft'):
            self.assertNotIn(flag, args)
        with self.assertRaisesRegex(ValueError, 'Unsupported speculation'):
            core.load('qwen4-cyber', {'spec': 'draft-mtp'})

    def test_qwen4_optional_lora_preserves_existing_launch_and_checks_local_file(self):
        lora = 'adapters/language test.gguf'
        with patch.object(core, 'load_env_file', return_value={'QWEN4_LORA': lora}), \
                patch.dict('os.environ', {}, clear=True):
            profile = core.load('qwen4')
            args = core.command(profile)
            with patch.dict('os.environ', {'QWEN4_LORA': ''}):
                stock_args = core.command(core.load('qwen4'))
            idx = args.index('--lora')
            self.assertEqual(args[idx + 1], core.model_arg(profile, lora))
            self.assertEqual(args[:idx] + args[idx + 2:], stock_args)
            with patch.dict('os.environ', {'QWEN4_LORA': '../other.gguf'}):
                with self.assertRaisesRegex(ValueError, 'relative to the models directory'):
                    core.load('qwen4')
            with patch('lib.swap.guard'), patch('lib.core.os.access', return_value=True), \
                    patch.object(Path, 'is_file', autospec=True,
                                 side_effect=lambda path: path.name != 'language test.gguf'):
                with self.assertRaisesRegex(ValueError, 'Configured LoRA file missing'):
                    core.preflight(profile)

    def test_seppia_uses_tested_windows_command_and_shared_qwen_weights(self):
        profile = core.load('seppia')
        args = core.command(profile)
        self.assertEqual(args[:3], [str(core.server_path(profile)), 'serve',
                                    core.model_arg(profile, profile['model'])])
        self.assertEqual(core.server_path(profile).name, 'seppia.exe')
        expected = {
            '--ctx': '262144', '--quant': 'kv=seal2,vision=bf16', '--kv-grow': 'on',
            '--model-id': profile['alias'], '--drafter': 'dflash2',
            '--drafter-path': core.model_arg(profile, profile['draft']),
            '--vision': core.model_arg(profile, profile['mmproj']),
            '--temperature': '1.0', '--top-p': '0.95', '--top-k': '20',
        }
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn('--embed-host', args)
        self.assertNotIn('--draft-tokens', args)
        self.assertEqual(core.model_artifacts('seppia', profile), core.manifest('models')['qwen4']
                         + core.manifest('models')['seppia'])

    def test_seppia_preflight_requires_both_shards_projector_and_drafter(self):
        p = core.load('seppia')
        root = core.artifact_root(p) / 'models'
        available = {root / artifact['file'] for artifact in core.model_artifacts('seppia', p)}
        with patch('lib.swap.guard'), patch('lib.core.os.access', return_value=True), \
                patch.object(Path, 'is_file', autospec=True, side_effect=lambda path: path in available), \
                patch('lib.core.socket.socket') as sock, patch.object(core, 'scope_active', return_value=False):
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            core.preflight(p)
            for path in available.copy():
                with self.subTest(path=path):
                    available.remove(path)
                    with self.assertRaisesRegex(ValueError, 'artifact missing'):
                        core.preflight(p)
                    available.add(path)

    def test_start_captures_both_streams_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            p = core.load('bolt35')
            command = ['bash', '-c', 'echo output; echo error >&2; exit 7']
            def execute(file, args, env):
                # Exercise the actual logging pipeline without starting a GPU server.
                result = subprocess.run(args[args.index('bash'):], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 7)
                self.assertEqual(result.stdout, 'output\nerror\n')
            with patch.object(core, 'ROOT', Path(temp)), patch.object(core, 'preflight'), \
                    patch.object(core, 'command', return_value=command), patch.object(core, 'wait_port'), \
                    patch('lib.core.os.execvpe', side_effect=execute):
                core.start(p)
                core.start(p)
            logs = list((Path(temp) / 'logs' / 'bolt35').glob('*/server.log'))
            self.assertEqual(len(logs), 2)
            for log in logs:
                self.assertEqual(log.read_text(), 'output\nerror\n')

    def test_retired_profiles_are_unavailable(self):
        for name in ('qwen36', 'bonsai2', 'bonsai2mtp'):
            with self.subTest(profile=name), self.assertRaisesRegex(ValueError, 'Unknown profile'):
                core.load(name)
            self.assertNotIn(name, core.manifest('models'))

    def test_preserved_profiles(self):
        for name, runtime, spec, batch, ubatch, kv in [
            ('swift15', 'win-b12110-cuda13.4', 'draft-mtp', 2048, 512, 'q8_0')]:
            p = core.load(name)
            self.assertEqual((p['runtime'], p['spec'], p['batch'], p['ubatch'], p['cache_k']),
                             (runtime, spec, batch, ubatch, kv))
            args = core.command(p)
            self.assertIn('131072', args)
            self.assertEqual('-md' in args, False)
            self.assertEqual('--fit' in args, False)

    def test_prompt_ram_cache_limits(self):
        for name in ('swift15', 'bolt35'):
            with self.subTest(profile=name):
                args = core.command(core.load(name))
                self.assertEqual(args[args.index('--cache-ram') + 1],
                                 '10240' if name == 'swift15' else '2048')
        with patch.dict('os.environ', {'LLAMA_SCOPE': 'swift15-trial-cache'}):
            args = core.command(core.load('swift15'))
            self.assertEqual(args[args.index('--cache-ram') + 1], '10240')

    def test_owned_scope_validation(self):
        with patch.dict('os.environ', {'LLAMA_SCOPE': 'unrelated'}):
            with self.assertRaises(ValueError):
                core.load('swift15')
        with patch.dict('os.environ', {'LLAMA_SCOPE': 'swift15-trial-abc123'}):
            self.assertEqual(core.load('swift15')['scope'], 'swift15-trial-abc123')

    def test_projector_arguments_and_missing_artifact(self):
        p = core.load('swift15')
        args = core.command(p)
        projector = core.artifact_root(p) / 'models' / p['mmproj']
        self.assertEqual(args[args.index('--mmproj') + 1], core.model_arg(p, p['mmproj']))
        for name in ('bolt35',):
            self.assertNotIn('--mmproj', core.command(core.load(name)))
        with patch('lib.swap.guard'), patch('lib.core.os.access', return_value=True), \
                patch.object(Path, 'is_file', autospec=True,
                             side_effect=lambda path: path != projector), \
                patch('lib.core.socket.socket') as sock, patch.object(core, 'scope_active') as active:
            with self.assertRaisesRegex(ValueError, 'artifact missing'):
                core.preflight(p)
            sock.assert_not_called()
            active.assert_not_called()

    def test_windows_profile_paths(self):
        p = core.load('swift15')
        self.assertEqual(p['platform'], 'windows')
        with patch.object(core, 'load_env_file', return_value={'LLAMA_WINDOWS_ROOT': 'D:\\Inference\\'}):
            args = core.command(p)
            self.assertEqual(args[0], '/mnt/d/Inference/runtimes/win-b12110-cuda13.4/llama-server.exe')
            self.assertEqual(args[args.index('-m') + 1],
                             'D:\\Inference\\models\\swift15\\Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf')
            self.assertEqual(core.artifact_root(p), Path('/mnt/d/Inference'))
        for value in ('relative\\path', '/mnt/c/AI', 'C:'):
            with patch.object(core, 'load_env_file', return_value={'LLAMA_WINDOWS_ROOT': value}):
                with self.assertRaisesRegex(ValueError, 'LLAMA_WINDOWS_ROOT'):
                    core.windows_root()
        self.assertEqual(core.load('bolt35')['platform'], 'windows')
        with patch('lib.core.json.loads', return_value={**core.json.loads(
                (core.ROOT / 'profiles' / 'bolt35.json').read_text()), 'platform': 'macos'}):
            with self.assertRaisesRegex(ValueError, 'platform'):
                core.load('bolt35')

    def check_windows_install(self, members):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'runtime.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                for name, data in members.items():
                    z.writestr(name, data)
            p = {'runtime': 'win-test', 'platform': 'windows', 'scope': 'swift15'}
            with patch.object(core, 'artifact_root', return_value=root), patch.object(core, 'load', return_value=p), \
                    patch.object(core, 'manifest', side_effect=[{'swift15': []}, {'win-test': [{}]}]), \
                    patch.object(core, 'fetch', return_value=archive), \
                    patch('lib.core.subprocess.check_output', return_value='test') as run:
                core.install('swift15')
            run.assert_called_with([str(root / 'runtimes/win-test/llama-server.exe'), '--list-devices'],
                                   cwd=root / 'runtimes/win-test', stderr=subprocess.STDOUT, text=True)
            return json.loads((root / 'runtimes/win-test/installation.json').read_text())

    def test_windows_install_flat_zip(self):
        info = self.check_windows_install({'llama-server.exe': b'server', 'cudart64_13.dll': b'cuda'})
        self.assertEqual((info['platform'], info['cuda_runtime_major']), ('windows', 13))
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            self.check_windows_install({'llama-server.exe': b'server'})
        for bad in ('../escape.dll', '/abs.dll', 'C:/drive.dll'):
            with self.assertRaisesRegex(ValueError, 'archive structure'):
                self.check_windows_install({'llama-server.exe': b'server', bad: b'x'})

    def test_windows_start_waits_for_port_and_runs_from_runtime(self):
        p = core.load('swift15')
        with patch.object(core, 'preflight'), patch.object(core, 'windows_port_free', side_effect=[False, True]), \
                patch('lib.core.time.sleep') as sleep, patch('lib.core.os.chdir') as chdir, \
                patch('lib.core.os.execvpe') as execute, tempfile.TemporaryDirectory() as temp, \
                patch.object(core, 'ROOT', Path(temp)):
            core.start(p)
        sleep.assert_called_once()
        chdir.assert_called_once_with(core.server_path(p).parent)
        self.assertNotIn(p['runtime'], execute.call_args.args[2].get('LD_LIBRARY_PATH', ''))
        with patch.object(core, 'windows_port_free', return_value=False), patch('lib.core.time.sleep'), \
                patch('lib.core.time.monotonic', side_effect=[0, 0, 1000]):
            with self.assertRaisesRegex(ValueError, 'cannot bind'):
                core.wait_port(1257, core.windows_port_free)

    def test_swap_start_waits_for_the_previous_windows_server(self):
        p = core.load('swift15')
        calls = []
        with patch.dict('os.environ', {'LLAMA_SWAP_MANAGED': '1'}), \
                patch.object(core, 'windows_server_running',
                             side_effect=lambda *a: calls.append(('running', a[1])) or len(calls) < 2), \
                patch.object(core, 'preflight', side_effect=lambda p: calls.append('preflight')), \
                patch.object(core, 'wait_port', side_effect=RuntimeError('stop here')), patch('lib.core.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'stop here'):
                core.start(p)
        # Bolt and Swift can pin different runtimes, so any runtime of this install counts.
        self.assertEqual(calls, [('running', True), ('running', True), 'preflight'])

    def test_manual_start_refuses_a_running_server_at_once(self):
        with patch.dict('os.environ'), patch.object(core, 'windows_server_running') as running, \
                patch.object(core, 'preflight', side_effect=ValueError('Port 1257 occupied')):
            core.os.environ.pop('LLAMA_SWAP_MANAGED', None)
            with self.assertRaisesRegex(ValueError, 'occupied'):
                core.start(core.load('swift15'))
        running.assert_not_called()

    def test_server_match_is_limited_to_this_install(self):
        p = core.load('swift15')
        with patch.object(core, 'powershell', return_value='0') as shell:
            core.windows_server_running(p)
            core.windows_server_running(p, any_runtime=True)
        one, every = (c.args[0] for c in shell.call_args_list)
        self.assertIn(core.windows_root() + '\\runtimes\\' + p['runtime'] + '\\', one)
        self.assertIn("StartsWith('" + core.windows_root() + "\\runtimes\\'", every)
        self.assertIn('Get-Process llama-server,seppia', every)
        seppia = core.load('seppia')
        with patch.object(core, 'powershell', return_value='0') as shell:
            core.windows_server_running(seppia)
        specific = shell.call_args.args[0]
        self.assertIn('Get-Process seppia ', specific)
        self.assertIn(core.windows_root() + '\\runtimes\\' + seppia['runtime'] + '\\', specific)

    def test_windows_stop_waits_for_server_exit(self):
        p = core.load('swift15')
        with patch('lib.swap.guard'), patch('lib.core.subprocess.run') as run, \
                patch.object(core, 'windows_server_running', side_effect=[True, False]) as running, \
                patch('lib.core.time.sleep'):
            core.stop(p)
        run.assert_called_once()
        self.assertEqual(running.call_count, 2)

    def test_linux_port_wait(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            sock.listen()
            port = sock.getsockname()[1]
            self.assertFalse(core.linux_port_free(port))
            with patch('lib.core.time.sleep'), patch('lib.core.time.monotonic', side_effect=[0, 1000]):
                with self.assertRaisesRegex(ValueError, 'Linux cannot bind'):
                    core.wait_port(port)
        self.assertTrue(core.linux_port_free(port))

    def test_invalid_overrides(self):
        for override in [{'ubatch': 8192}, {'port': 0}, {'context': -1}, {'spec': 'draft-dflash'}]:
            with self.assertRaises(ValueError):
                core.load('swift15', override)

    def test_failed_download_never_promoted(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            def download(*args, **kwargs):
                (base / 'model.part').write_bytes(b'bad')
            with patch('lib.core.subprocess.run', side_effect=download):
                with self.assertRaises(ValueError):
                    core.fetch(base, {'file': 'model', 'url': 'https://example.invalid/model', 'sha256': '0' * 64})
            self.assertFalse((base / 'model').exists())
            self.assertTrue((base / 'model.part').exists())

    def test_port_conflict_before_scope_checks(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            sock.listen()
            p = core.load('swift15', {'port': sock.getsockname()[1]})
            with patch('lib.swap.guard'), patch('lib.core.os.access', return_value=True), \
                    patch.object(Path, 'is_file', return_value=True), patch('lib.core.scope_active') as active:
                with self.assertRaisesRegex(ValueError, 'occupied'):
                    core.preflight(p)
                active.assert_not_called()

    def test_manifests_include_all_model_files(self):
        for name in core.PROFILES:
            p = core.load(name)
            files = {a['file'] for a in core.model_artifacts(name, p)}
            self.assertIn(p['model'], files)
            if 'draft' in p:
                if p.get('backend') == 'seppia':
                    self.assertTrue({p['draft'] + '/config.json', p['draft'] + '/model.safetensors'} <= files)
                else:
                    self.assertIn(p['draft'], files)
            if p.get('mmproj'):
                self.assertIn(p['mmproj'], files)




if __name__ == '__main__':
    unittest.main()
