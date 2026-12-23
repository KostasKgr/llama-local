#!/usr/bin/env python3
"""Measure oMLX rendered prompt size, streamed generation and live activity."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import sys
from threading import Event
from time import monotonic, time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib import probes


def append(stream, record):
    print(json.dumps(record, separators=(',', ':')), file=stream, flush=True)


def activity_snapshot(base, key=None):
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    with urlopen(Request(base + '/admin/api/activity', headers=headers), timeout=4) as response:
        return json.load(response)['active_models']


def activity(base, path, stopped, interval, key):
    """Keep the per-request counters keyed by engine request ID."""
    with path.open('x') as stream:
        while not stopped.is_set():
            started = monotonic()
            try:
                body = activity_snapshot(base, key)
                append(stream, dict(at=time(), activity=body))
            except (OSError, ValueError, KeyError) as error:
                append(stream, dict(at=time(), error=str(error)))
            stopped.wait(max(0, interval - (monotonic() - started)))


def prompt(base, model, target, generate, marker):
    prefix = f'Archive exercise for session {marker}. Read the plain text below.\n'
    filler = ' Grey hills surround the quiet village and footpaths follow the river between farms.'
    if generate:
        task = ('Write 400 numbered, distinct observations about daily life in an invented village. '
                'Use at least twelve words per observation. Continue until the response budget ends.')
    else:
        task = f'The archive marker is {marker}. Reply with only the exact archive marker.'
    suffix = f'\nEnd of archive. {task}'

    def messages(text):
        return [{'role': 'user', 'content': prefix + text + suffix}]

    def count(messages):
        payload = {'model': model, 'messages': messages,
                   'chat_template_kwargs': {'reasoning_effort': 'max'}}
        return probes.request(base, '/v1/tokenize', payload, timeout=90)['count']

    # Tune the repeat count, then account for the remainder with a one-token suffix.
    initial = count(messages(''))
    per_repeat = (count(messages(filler * 64)) - initial) / 64
    repeats = max(0, int((target - initial) / per_repeat) - 2)
    padding = filler * repeats
    actual = count(messages(padding))
    for _ in range(5):
        if actual == target:
            return messages(padding), actual
        if actual > target:
            adjustment = max(1, int((actual - target) / per_repeat))
            padding = filler * max(0, repeats - adjustment)
            repeats = max(0, repeats - adjustment)
        else:
            short = target - actual
            padding += ' X' * short
        actual = count(messages(padding))
    if abs(actual - target) > 2:
        raise ValueError(f'Could not tune rendered prompt to {target} tokens. Got {actual}')
    return messages(padding), actual


def stream_request(base, args, label, messages, rendered, limit, marker, traces, cold=False):
    body = {'model': args.model, 'messages': messages, 'reasoning_effort': 'max',
            'max_tokens': limit, 'stream': True, 'stream_options': {'include_usage': True}}
    request = Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    entry = {'label': label, 'rendered': rendered, 'limit': limit, 'start': time(), 'cold': cold}
    content = []
    with traces.open('a') as trace:
        try:
            with urlopen(request, timeout=args.timeout) as response:
                entry['request_id'] = response.headers.get('X-oMLX-Request-ID')
                entry['headers_at'] = time()
                for line in response:
                    if not line.startswith(b'data:'):
                        continue
                    payload = line[5:].strip()
                    if payload == b'[DONE]':
                        entry['done'] = True
                        break
                    event = json.loads(payload)
                    if event.get('error'):
                        raise ValueError(event['error'])
                    now = time()
                    if event.get('usage'):
                        entry['usage'] = event['usage']
                    for choice in event.get('choices', []):
                        delta = choice.get('delta', {})
                        text = delta.get('content') or ''
                        thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                        content.append(text)
                        if text or thought:
                            entry.setdefault('first_token', now)
                            entry['last_token'] = now
                            append(trace, {'label': label, 'at': now, 'request_id': entry['request_id'],
                                           'text_chars': len(text), 'reasoning_chars': len(thought)})
                        if choice.get('finish_reason'):
                            entry['finish'] = choice['finish_reason']
        except HTTPError as error:
            entry['http_status'] = error.code
            entry['error'] = error.read(2048).decode(errors='replace')
        except (OSError, ValueError) as error:
            entry['error'] = str(error)
    entry['end'] = time()
    entry['marker_ok'] = marker in ''.join(content)
    return entry


def benchmark(args, key):
    base = args.base.rstrip('/')
    marker = 'ARCHIVE-' + uuid4().hex[:12].upper()
    is_decode = args.kind == 'decode'
    if args.kind == 'boundary':
        # One token of slack accounts for a renderer adding a special token.
        target = args.context - args.output - 1
    else:
        target = args.context
    messages, rendered = prompt(base, args.model, target, is_decode, marker)
    requests = [('cold', args.output, messages, rendered)]
    if args.kind == 'prefill':
        requests.append(('warm', args.output, messages, rendered))
    if args.kind == 'boundary':
        over_prompt, over_count = prompt(base, args.model, args.context + 3, False, marker)
        requests.extend([('over-total', args.output + 4, messages, rendered),
                         ('over-prompt', 1, over_prompt, over_count)])

    stopped = Event()
    results = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        sampler = pool.submit(activity, base, args.directory / 'activity.jsonl', stopped, args.interval, key)
        try:
            for label, limit, payload, count in requests:
                result = stream_request(base, args, label, payload, count, limit, marker,
                                        args.directory / 'stream.jsonl', cold=label == 'cold')
                results.append(result)
                print(json.dumps(result), flush=True)
        finally:
            stopped.set()
            sampler.result()
    (args.directory / 'requests.json').write_text(json.dumps(results, indent=2) + '\n')
    if not results[0].get('done') or not results[0].get('usage'):
        raise SystemExit('Cold request did not complete with token usage')
    if abs(results[0]['usage']['prompt_tokens'] - rendered) > 2:
        raise SystemExit('Server usage did not match the rendered prompt length')
    if args.kind == 'prefill' and any(not row['marker_ok'] or not row.get('done') for row in results):
        raise SystemExit('Prefill marker or completion check failed')
    if args.kind == 'boundary' and results[-1].get('http_status') != 400:
        raise SystemExit('Server did not reject a rendered prompt above its configured limit')
    if is_decode and results[0]['usage']['completion_tokens'] < 0.9 * args.output:
        raise SystemExit('Decode finished short of the target')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('prefill', 'decode', 'boundary', 'activity'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--base', default='http://127.0.0.1:18000')
    parser.add_argument('--model', default='mistral-nano')
    parser.add_argument('--context', type=int, default=190000)
    parser.add_argument('--output', type=int, default=3000)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--interval', type=float, default=0.25)
    parser.add_argument('--admin-settings', type=Path,
                        help='Read the activity API key from the Mac-local oMLX settings')
    args = parser.parse_args()
    if args.interval <= 0 or args.output <= 0 or args.context <= 0:
        parser.error('sampling interval, output allowance, and context must be positive')
    key = None
    if args.admin_settings:
        if urlsplit(args.base).hostname not in {'localhost', '127.0.0.1', '::1'}:
            parser.error('--admin-settings requires a loopback base URL')
        key = json.loads(args.admin_settings.read_text())['auth']['api_key']
    activity_snapshot(args.base.rstrip('/'), key)
    args.directory.mkdir(parents=True, exist_ok=False)
    if args.kind == 'activity':
        stopped = Event()
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())
        signal.signal(signal.SIGINT, lambda *_: stopped.set())
        activity(args.base.rstrip('/'), args.directory / 'activity.jsonl', stopped, args.interval, key)
    else:
        benchmark(args, key)


if __name__ == '__main__':
    main()
