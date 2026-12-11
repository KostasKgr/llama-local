"""Fresh-process API smoke check; always cleans up its owned server."""
import base64
import json
import os
import uuid
from pathlib import Path
import subprocess
import signal
import struct
import sys
import time
import zlib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib import core, probes

def interrupted(signum, frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM, interrupted)

name = sys.argv[1]
os.environ['LLAMA_SCOPE'] = name + '-trial-' + uuid.uuid4().hex
p = core.load(name)
if probes.gpu()[0] > 2048:
    raise ValueError('GPU is occupied; leave its owner running and retry when free')
core.preflight(p)
out = core.ROOT / 'logs' / name / time.strftime('smoke-%Y%m%d-%H%M%S')
out.mkdir(parents=True, exist_ok=False)
record = {**core.snapshot(name), 'stable': False}
base = f"http://127.0.0.1:{p['port']}"
generation = ({'max_tokens': 2048} if p.get('reasoning_effort') == 'high' else
              {'max_tokens': 32, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}})
if name == 'gyros':
    generation['reasoning_effort'] = 'none'
text_question, text_answer = 'What is 2 + 2? Answer with the number only.', '4'
if name in ('qwen4', 'qwen4-cyber', 'seppia'):
    text_question = 'Work through 47 times 68 plus 19, then give only the final number.'
    text_answer = '3215'
process = None
try:
    with (out / 'server.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(core.ROOT / 'llama.py'), 'start', name], stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + (960 if name == 'gyros' else 300)
    while True:
        if process.poll() is not None:
            raise RuntimeError('Server exited during startup')
        try:
            if probes.request(base, '/health', timeout=2)['status'] == 'ok':
                break
        except Exception:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError('Startup timeout')
        time.sleep(1)
    record['models'] = probes.request(base, '/v1/models')
    assert any(m['id'] == p['alias'] for m in record['models']['data'])
    record['response'] = probes.request(base, '/v1/chat/completions', {
        'model': p['alias'], 'messages': [{'role': 'user', 'content': text_question}], **generation})
    message = record['response']['choices'][0]['message']
    assert text_answer in message['content']
    if name in ('qwen4', 'qwen4-cyber', 'seppia'):
        assert message.get('reasoning_content'), 'Expected reasoning with the default high effort'
    if name == 'seppia':
        stats = record['seppia_stats'] = probes.request(base, '/v1/stats')
        assert stats['kv']['max_tokens'] == p['context'] and stats['kv']['format'] == p['kv']
        assert stats['drafter']['kind'] == p['spec'] and stats['has_vision']
    if name == 'gyros':
        from experiments.strata_benchmark import validate_api
        record['strata_api'] = validate_api(base, p['alias'])
    if name == 'bonsai25':
        from experiments.bonsai_probe import validate_api
        record['bonsai_api'] = validate_api(base, p['alias'], p['spec'])
    if p.get('mmproj'):
        # Generate two solid PNGs locally: no external image dependency or download.
        def chunk(kind, data):
            return (struct.pack('>I', len(data)) + kind + data +
                    struct.pack('>I', zlib.crc32(kind + data)))

        size = 160 if name == 'seppia' else 128
        image_generation = ({'temperature': 0, 'reasoning_effort': 'high', 'max_tokens': 256}
                            if name == 'seppia' else generation)
        record['vision'] = []
        for color, rgb in [('red', b'\xff\x00\x00'), ('blue', b'\x00\x00\xff')]:
            png = (b'\x89PNG\r\n\x1a\n' +
                   chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)) +
                   chunk(b'IDAT', zlib.compress((b'\x00' + rgb * size) * size)) +
                   chunk(b'IEND', b''))
            response = probes.request(base, '/v1/chat/completions', {
                'model': p['alias'], 'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {
                        'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
                    {'type': 'text', 'text': 'What color is this image? Answer with one color word only.'}]}],
                **image_generation})
            record['vision'].append({'expected': color, 'response': response})
            assert color in response['choices'][0]['message']['content'].lower()
    if name == 'gyros':
        from lib import strata
        _, run = strata.owner(p)
        owner = json.loads((run / 'owner.json').read_text())
        readers = [child for child in owner['children'] if child
                   and Path(child['exe'].replace('\\', '/')).name == 'strata-vision.exe']
        assert len(readers) == 1, 'Expected one owned vision reader'
        assert '--gpu' not in readers[0]['cmd'], 'Vision reader must use CPU only'
        record['vision_reader'] = readers[0]
    record['scope'] = subprocess.check_output(['systemctl', '--user', 'show', p['scope'] + '.scope',
        '-p', 'MemoryHigh', '-p', 'MemoryMax', '-p', 'MemorySwapMax'], text=True)
    assert 'MemoryHigh=8589934592' in record['scope'] and 'MemoryMax=9663676416' in record['scope'] and 'MemorySwapMax=0' in record['scope']
    record['gpu'] = probes.gpu()
    record['stable'] = True
finally:
    if process is not None:
        if name == 'gyros':
            from lib import strata
            strata.stop(p)
        else:
            probes.stop(p['scope'])
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        # A following run must not find a Windows server still holding the port and VRAM.
        core.wait_windows_exit(p)
    if record.get('vision_reader'):
        reader = record['vision_reader']
        actual = json.loads(strata.helper('identity', '--pid', str(reader['pid'])).stdout)
        record['vision_reader_stopped'] = actual is None or actual['created'] != reader['created']
        assert record['vision_reader_stopped'], 'Owned vision reader survived cleanup'
    (out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(out)
