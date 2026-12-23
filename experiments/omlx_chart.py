#!/usr/bin/env python3
"""Plot observed oMLX phase counter deltas in two-second wall-time buckets."""
from argparse import ArgumentParser
from collections import defaultdict
from html import escape
import json
from pathlib import Path


BUCKET = 2


def samples(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def rates(events, phase, start, end, request_id=None, model='qwen4-nano-mlx'):
    phase_name, counter = {
        'Prefill': ('prefilling', 'processed'),
        'Decode': ('generating', 'generated_tokens'),
    }[phase]
    previous = {}
    buckets = defaultdict(int)
    for event in events:
        when = event['at']
        if when < start or 'activity' not in event:
            continue
        if when > end:
            break
        index = int((when - start) // BUCKET)
        for engine in event['activity']['models']:
            if engine['id'] != model:
                continue
            for row in engine.get(phase_name, []):
                if phase == 'Prefill' and row.get('phase', 'prefill') != 'prefill':
                    continue
                identity = row.get('request_id')
                if not identity or (request_id and identity != request_id):
                    continue
                count = row[counter]
                last = previous.get(identity)
                previous[identity] = (when, count)
                if last is not None and when - last[0] <= BUCKET and count >= last[1]:
                    buckets[index] += count - last[1]
    return {bucket: count / BUCKET for bucket, count in buckets.items()}


def plot(title, series):
    width, height = 600, 160
    xmax = max((key + 1 for values in series.values() for key in values), default=1)
    ymax = max((value for values in series.values() for value in values.values()), default=1)
    ymax = max(1, ymax)

    def x(bucket):
        return bucket / xmax * width

    def y(value):
        return height - value / ymax * height

    parts = [f'<section><h2>{escape(title)}</h2>',
             '<div class="chart"><div class="y-axis">']
    for i in range(4, -1, -1):
        parts.append(f'<span>{i * ymax / 4:,.0f}</span>')
    parts.append(
        f'</div><svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" role="img" '
        f'aria-label="{escape(title)} in tokens per second"><g class="grid">'
    )
    for i in range(5):
        yy = y(i * ymax / 4)
        parts.append(f'<path d="M 0 {yy} H {width}"/>')
    parts.append('</g>')
    for i, values in enumerate(series.values(), 1):
        last = None
        path = []
        for bucket, value in sorted(values.items()):
            verb = 'L' if last is not None and bucket == last + 1 else 'M'
            xx, yy = x(bucket + 0.5), y(value)
            path.append(f'{verb}{xx:.1f},{yy:.1f}')
            parts.append(f'<circle class="s{i}" cx="{xx:.1f}" cy="{yy:.1f}" r="2"/>')
            last = bucket
        parts.append(f'<path class="trace s{i}" d="{" ".join(path)}"/>')
    parts.append('</svg><div class="x-ticks">')
    for i in range(5):
        parts.append(f'<span>{i * xmax * BUCKET / 4:.0f}</span>')
    parts.append('</div><div class="x-label">Elapsed seconds</div></div><ul>')
    for i, (label, values) in enumerate(series.items(), 1):
        suffix = '' if values else ' (no progress data)'
        parts.append(f'<li><span class="swatch s{i}"></span>{escape(label + suffix)}</li>')
    parts.append('</ul></section>')
    return '\n'.join(parts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prefill', type=Path)
    parser.add_argument('--decode', type=Path, nargs='*', default=[])
    parser.add_argument('--agentic', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    panels = []
    if args.prefill:
        observations = samples(args.prefill / 'activity.jsonl')
        runs = json.loads((args.prefill / 'requests.json').read_text())
        series = {row['label'].capitalize(): rates(
            observations, 'Prefill', row['start'], row.get('first_token', row['end']),
            row.get('request_id')) for row in runs}
        panels.append(plot('190K prompt prefill', series))
    if args.decode:
        series = {}
        for path in args.decode:
            row = json.loads((path / 'requests.json').read_text())[0]
            start = row.get('first_token', row['start'])
            series[f"{row['rendered']:,} prompt tokens"] = rates(
                samples(path / 'activity.jsonl'), 'Decode', start, row['end'], row.get('request_id'))
        panels.append(plot('Long-context decode', series))
    if args.agentic:
        for phase in ('Prefill', 'Decode'):
            series = {}
            for path in args.agentic:
                observed = samples(path / 'activity.jsonl')
                window = json.loads((path / 'window.json').read_text())
                series[window['label']] = rates(observed, phase, window['start'], window['end'])
            panels.append(plot(f'T3 agentic {phase.lower()}', series))
    if not panels:
        parser.error('specify at least one benchmark output directory')
    style = """
html {font-family:var(--font-sans,system-ui,sans-serif);color:var(--foreground,currentColor)}
h1,h2 {font-size:18px;margin:0 0 6px}
p,li {font-size:16px}
section {margin:20px 0}
.chart {display:grid;grid-template-columns:60px minmax(0,1fr);align-items:center;font-size:14px}
.y-axis {height:176px;text-align:right;padding-right:10px;display:flex;flex-direction:column;justify-content:space-between}
svg {width:100%;height:160px;display:block;overflow:visible}
.x-ticks,.x-label {grid-column:2}
.x-ticks {display:flex;justify-content:space-between}
.x-label {text-align:center}
.grid path {stroke:var(--border,#bbb);fill:none;vector-effect:non-scaling-stroke}
.s1 {--series:var(--chart-1,#244ac8)}
.s2 {--series:var(--chart-2,#008378)}
.s3 {--series:var(--chart-3,#bc6400)}
.s4 {--series:var(--chart-4,#7a32be)}
.trace {stroke:var(--series);fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
circle {fill:var(--series)}
ul {display:flex;flex-wrap:wrap;gap:8px 18px;list-style:none;padding:0}
.swatch {display:inline-block;width:11px;height:11px;margin-right:6px;background:var(--series)}
"""
    args.output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1"><title>Mistral 5 Nano benchmarks</title>'
        f'<style>{style}</style><h1>Mistral 5 Nano benchmarks</h1>'
        '<p>Tokens/s in 2-second buckets from observed counter changes. Gaps indicate missing '
        'progress samples. Brief requests and unsampled phase tails can be undercounted.</p>'
        + '\n'.join(panels) + '</html>\n')


if __name__ == '__main__':
    main()
