import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.omlx_smoke import overlapping
from lib import core, omlx, opencode, pi, swap


class OmlxTests(unittest.TestCase):
    def test_combined_profile_preserves_qwen_and_registers_only_nano(self):
        profile = core.load('qwen4-nano-mlx')
        qwen = core.load('qwen4-mlx')
        settings = omlx.settings(profile)['models']
        self.assertEqual(settings['qwen4-mlx'], omlx.settings(qwen)['models']['qwen4-mlx'])
        nano = settings['qwen4-nano-mlx']
        self.assertTrue(nano['mtp_enabled'])
        self.assertFalse(nano['trust_remote_code'])
        self.assertEqual(nano['chat_template_kwargs'], {'reasoning_effort': 'max'})
        self.assertEqual(profile['runtime'], 'omlx-0.8.8')
        self.assertEqual(qwen['runtime'], 'omlx-0.8.6')
        self.assertEqual(pi.model_config(profile)['thinkingLevelMap']['medium'], 'max')
        self.assertEqual(pi.model_config(profile)['thinkingLevelMap']['max'], 'max')
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'models.json'
            pi.add('qwen4-nano-mlx', config)
            models = json.loads(config.read_text())['providers'][pi.PROVIDER]['models']
            self.assertEqual([(m['id'], m['name']) for m in models],
                             [('mac-studio/mistral-nano', 'Mistral 5 Nano')])
            self.assertNotIn('baseUrl', models[0])

    def test_combined_scan_root_is_idempotent_and_rejects_extra_checkpoints(self):
        profile = core.load('qwen4-nano-mlx')
        models = omlx.deployments('qwen4-nano-mlx', profile)
        with tempfile.TemporaryDirectory() as directory, patch.object(core, 'ROOT', Path(directory)):
            base = omlx.state(profile)
            base.mkdir(parents=True)
            for _, p in models:
                omlx.model_dir(p).mkdir(parents=True)
            omlx.prepare_scan_root(base, models)
            omlx.prepare_scan_root(base, models)
            self.assertEqual({entry.name for entry in (base / 'models').iterdir()},
                             {'qwen4-mlx', 'qwen4-nano-mlx'})
            (base / 'models' / 'another-model').mkdir()
            with self.assertRaisesRegex(ValueError, 'Unexpected model entry'):
                omlx.prepare_scan_root(base, models)

    def test_combined_peer_is_opt_in(self):
        peer = json.loads(swap.config(with_mistral_nano=True))['peers']['mac-studio']
        self.assertEqual(peer['models'], ['qwen4-35b-a3b-mlx', 'mistral-nano'])
        self.assertEqual(peer['proxy'], 'http://127.0.0.1:18000')

    def test_isolated_loopback_and_speculation_settings(self):
        profile = core.load('qwen4-mlx')
        self.assertNotIn('qwen4-mlx', swap.PROFILES)
        command = core.command(profile)
        self.assertEqual(command[command.index('--host') + 1], '127.0.0.1')
        self.assertEqual(command[command.index('--max-concurrent-requests') + 1], '4')
        self.assertEqual(command[command.index('--hot-cache-max-size') + 1], '36GB')
        self.assertEqual(command[command.index('--paged-ssd-cache-max-size') + 1], '48GB')
        for mode, flags in [('dflash2', (True, False)), ('draft-mtp', (False, True)),
                            ('none', (False, False))]:
            profile = core.load('qwen4-mlx', {'spec': mode})
            model = omlx.settings(profile)['models']['qwen4-mlx']
            self.assertEqual((model['dflash_enabled'], model['mtp_enabled']), flags)
            self.assertEqual(omlx.state(profile).name, mode)
            self.assertEqual('dflash_draft_model' in model, mode == 'dflash2')
        with self.assertRaisesRegex(ValueError, 'Unsupported oMLX settings'):
            core.load('qwen4-mlx', {'batch': 8})

    def test_lock_excludes_other_modes_and_releases(self):
        profile = core.load('qwen4-mlx', {'spec': 'none'})
        with tempfile.TemporaryDirectory() as directory, patch.object(core, 'ROOT', Path(directory)):
            self.assertFalse(omlx.active(profile))
            with omlx.locked(profile):
                second = dict(profile, spec='dflash2')
                self.assertTrue(omlx.active(second))
                with self.assertRaisesRegex(ValueError, 'already running'):
                    with omlx.locked(second):
                        self.fail('Concurrent oMLX launch acquired the lock')
            self.assertFalse(omlx.active(profile))

    def test_overlap_uses_text_chunks_instead_of_open_streams(self):
        self.assertTrue(overlapping([{'deltas': [1, 4]}, {'deltas': [2, 5]}]))
        self.assertFalse(overlapping([{'deltas': [1, 2]}, {'deltas': [2, 3]}]))

    def test_tunnel_picks_its_own_endpoint(self):
        windows = core.load('qwen4')
        mac = core.load('qwen4-mlx', {'port': 18000})
        base = 'http://127.0.0.1:18000/v1'

        original = pi.merge('{}', windows)
        provider = json.loads(pi.merge(original, mac))['providers'][pi.PROVIDER]
        self.assertEqual(provider['baseUrl'], 'http://127.0.0.1:1235/v1')
        self.assertEqual(provider['models'][-1]['baseUrl'], base)

        original = opencode.merge('{}', windows)
        providers = json.loads(opencode.merge(original, mac))['providers']
        self.assertEqual(providers[opencode.PROVIDER], json.loads(original)['providers'][opencode.PROVIDER])
        self.assertEqual(providers['omlx']['settings']['baseURL'], base)
