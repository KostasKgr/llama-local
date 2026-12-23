#!/usr/bin/env python3
"""Verify text streaming and overlapping decode on an existing oMLX server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib import core, omlx, probes


def stream(base, profile, label, gate, prompt_padding):
    payload = {
        'model': profile['alias'],
        'messages': [
            {'role': 'system', 'content': f'Test run {label}. ' + prompt_padding},
            {'role': 'user', 'content': f'Begin with {label} on its own line. Then list '
             'the numbers 1 through 200, one number and its square per line.'},
        ],
        'reasoning_effort': profile.get('pi_default_reasoning', 'none'),
        'temperature': 0,
        'max_tokens': 4096 if profile.get('pi_default_reasoning') else 512,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    request = Request(base + '/v1/chat/completions', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json'})
    if gate is not None:
        gate.wait(timeout=10)
    started = time.monotonic()
    text = []
    deltas = []
    usage = {}
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if event.get('error'):
                raise ValueError(f'{label} failed: {event["error"]}')
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                content = choice.get('delta', {}).get('content')
                if content:
                    text.append(content)
                    deltas.append(time.monotonic())
        else:
            raise ValueError(f'{label} stream ended without a completion marker')
    if label not in ''.join(text) or len(deltas) < 2:
        raise ValueError(f'{label} did not stream the expected answer')
    return {'label': label, 'deltas': deltas, 'usage': usage,
            'ttft_s': round(deltas[0] - started, 3),
            'elapsed_s': round(time.monotonic() - started, 3)}


def overlapping(streams):
    return max(s['deltas'][0] for s in streams) < min(s['deltas'][-1] for s in streams)


def run(profile, port, prompt_padding):
    base = f'http://127.0.0.1:{port or profile["port"]}'
    expected = {p['alias'] for _, p in omlx.deployments(omlx.model_dir(profile).name, profile)}
    health = probes.request(base, '/health', timeout=10)
    if health.get('status') != 'healthy' or health['engine_pool']['loaded_count'] != len(expected):
        raise ValueError('Expected a healthy oMLX server with the configured models loaded')
    models = probes.request(base, '/v1/models', timeout=10)
    if not expected <= {model['id'] for model in models['data']}:
        raise ValueError('oMLX model aliases do not match the profile')
    settings_path = omlx.state(profile) / 'settings.json'
    if 'companion' in profile and settings_path.is_file():
        key = json.loads(settings_path.read_text()).get('auth', {}).get('api_key')
        headers = {'Authorization': f'Bearer {key}'} if key else {}
        with urlopen(Request(base + '/api/status', headers=headers), timeout=10) as response:
            status = json.load(response)
    else:
        status = probes.request(base, '/api/status', timeout=10)
    if status['active_requests'] or status['waiting_requests']:
        raise ValueError('oMLX is already serving requests')

    # Repeat the same prompts concurrently so this also exercises warm reuse.
    count = profile['parallel']
    labels = tuple(f'BLUEPRINT-{chr(65 + index)}' for index in range(count))
    serial = [stream(base, profile, label, None, prompt_padding) for label in labels]
    gate = threading.Barrier(count)
    with ThreadPoolExecutor(max_workers=count) as pool:
        parallel = list(pool.map(lambda label: stream(base, profile, label, gate, prompt_padding),
                                 labels))
    overlap = overlapping(parallel)
    for result in (*serial, *parallel):
        del result['deltas']
    print(json.dumps({'model': profile['alias'], 'serial': serial, 'parallel_warm': parallel,
                      'decode_overlap': overlap}, indent=2))
    if not overlap:
        raise ValueError(f'The {count} concurrent requests did not overlap while generating text')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=('qwen4-mlx', 'qwen4-nano-mlx'))
    parser.add_argument('--port', type=int, help='oMLX loopback port or SSH tunnel port')
    parser.add_argument('--prompt-file', type=Path, help='Additional system prompt text for each request')
    args = parser.parse_args()
    padding = args.prompt_file.read_text() if args.prompt_file else ''
    run(core.load(args.profile), args.port, padding)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
