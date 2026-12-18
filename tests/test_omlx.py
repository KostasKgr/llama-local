import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.omlx_smoke import overlapping
from lib import core, omlx, opencode, pi, swap


class OmlxTests(unittest.TestCase):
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
