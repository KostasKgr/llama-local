"""Register pinned profiles in PI's models.json without changing client defaults."""
import copy
import difflib
import json
import os
from pathlib import Path
from . import core, jsonc
from .opencode import write_config

PROVIDER = 'llama-local'
ENV_KEY = 'LLAMA_PI_BASE_URL'
# llama-swap's public port: the shared endpoint when LLAMA_PI_BASE_URL is unset.
SHARED_PORT = 1235


def default_config():
    return str(Path(os.environ.get('PI_CODING_AGENT_DIR', '~/.pi/agent')) / 'models.json')


def model_config(profile, output_tokens=None):
    metadata = profile['opencode']
    output = metadata['output_tokens'] if output_tokens is None else output_tokens
    if type(output) is not int or not 0 < output <= profile['context']:
        raise ValueError('Output tokens must be positive and fit within context')
    reasoning = metadata.get('reasoning', False)
    model = {
        'id': profile['alias'], 'name': metadata['name'],
        'input': metadata['modalities']['input'],
        'contextWindow': profile['context'], 'maxTokens': output,
        'reasoning': reasoning,
        'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0},
        'compat': {
            'supportsStore': False, 'supportsDeveloperRole': False,
            'supportsReasoningEffort': False, 'maxTokensField': 'max_tokens',
            'thinkingFormat': 'chat-template',
            'chatTemplateKwargs': {'enable_thinking': {'$var': 'thinking.enabled'}},
        },
    }
    if reasoning:
        # The endpoint has a boolean switch, not measured effort presets.
        model['thinkingLevelMap'] = {
            'minimal': None, 'low': None, 'medium': None, 'high': 'high',
            'xhigh': None, 'max': None,
        }
        efforts = {variant['reasoningEffort']
                   for variant in metadata.get('variants', {}).values()
                   if 'reasoningEffort' in variant}
        if efforts:
            # Match explicit OpenCode presets through the same wire parameter.
            model['thinkingLevelMap'] = {
                'off': 'none' if 'none' in efforts else None,
                **{level: level if level in efforts else None
                   for level in ('minimal', 'low', 'medium', 'high', 'xhigh', 'max')},
            }
            model['compat']['supportsReasoningEffort'] = True
            model['compat']['thinkingFormat'] = 'openai'
            del model['compat']['chatTemplateKwargs']
        if default_effort := profile.get('pi_default_reasoning'):
            # The shared Pi settings start at medium. Map that choice for this model.
            if default_effort not in efforts:
                raise ValueError('Pi default reasoning must be an available effort')
            model['thinkingLevelMap']['medium'] = default_effort
    return model


def merge(source, profile, output_tokens=None, update=False, base_url=None, model_base_url=None, inherit=False):
    # PI reads strict JSON. The span parser also rejects duplicate object keys.
    base = f'http://127.0.0.1:{profile["port"]}/v1' if base_url is None else base_url
    existing = jsonc.parse(source).value
    json.loads(source)
    providers = existing.get('providers', {})
    if not isinstance(providers, dict):
        raise ValueError('Expected object at providers')
    provider = providers.get(PROVIDER, {})
    if not isinstance(provider, dict):
        raise ValueError(f'Expected object at providers.{PROVIDER}')
    models = copy.deepcopy(provider.get('models', []))
    if not isinstance(models, list):
        raise ValueError('Expected models array')
    seen = set()
    for model in models:
        if not isinstance(model, dict) or not isinstance(model.get('id'), str) or not model['id']:
            raise ValueError('Every model needs a nonempty string id')
        if model['id'] in seen:
            raise ValueError(f'Duplicate model id: {model["id"]}')
        seen.add(model['id'])
    desired = model_config(profile, output_tokens)
    if model_base_url is None and profile.get('backend') == 'omlx' and not inherit:
        model_base_url = base
    if model_base_url is not None:
        model_base_url = core.resolve_base_url(profile, 'MODEL_BASE_URL', {'MODEL_BASE_URL': model_base_url})
        desired.update(baseUrl=model_base_url, api='openai-completions')
    current = next((m for m in models if m['id'] == profile['alias']), None)
    changes, conflicts = [], []

    def combine(current, wanted, path):
        for key, value in wanted.items():
            target = path + [key]
            if key not in current:
                current[key] = copy.deepcopy(value)
            elif isinstance(value, dict):
                if not isinstance(current[key], dict):
                    raise ValueError(f'Expected object at {".".join(target)}')
                combine(current[key], value, target)
            elif current[key] != value:
                conflicts.append('.'.join(target))
                current[key] = copy.deepcopy(value)

    if current is None:
        models.append(desired)
    else:
        # Per-model transport overrides take precedence over provider settings.
        # Refuse to leave the selected alias on a different endpoint or protocol.
        if 'api' in current:
            desired['api'] = 'openai-completions'
        if 'baseUrl' in current and model_base_url is None and not inherit:
            desired['baseUrl'] = base
        combine(current, desired, ['models', profile['alias']])
        if inherit and 'baseUrl' in current:
            # The shared endpoint is inherited, so a leftover per-model URL must go.
            conflicts.append(f'models.{profile["alias"]}.baseUrl')
            if update:
                del current['baseUrl']
    wanted = {
        'baseUrl': base,
        'api': 'openai-completions',
    }
    if model_base_url is not None and provider:
        wanted = {}
    for key, value in wanted.items():
        if key in provider and provider[key] != value:
            conflicts.append(key)
        if provider.get(key) != value:
            changes.append((key, value))
    # Preserve custom authentication, including environment references.
    if 'apiKey' not in provider:
        changes.append(('apiKey', 'llama-local'))
    if provider.get('models') != models:
        changes.append(('models', models))
    if conflicts and not update:
        raise ValueError('Conflicting settings: ' + ', '.join(conflicts) + '; use --update to replace those fields')
    for key, value in changes:
        source = jsonc.set_value(source, ['providers', PROVIDER, key], value)
    return source


def add(name, config, dry_run=False, update=False, context=None, port=None, output_tokens=None, model_base_url=None):
    profile = core.load(name, {'context': context, 'port': port})
    # oMLX defaults to the shared endpoint, so llama-swap routes it to the Mac.
    # An explicit --port or --model-base-url keeps a direct per-model URL.
    inherit = profile.get('backend') == 'omlx' and port is None and model_base_url is None
    if inherit:
        base = core.resolve_base_url({'port': SHARED_PORT}, ENV_KEY)
        if peer := profile.get('peer'):
            profile['alias'] = f'{peer}/{profile["alias"]}'
    elif profile.get('backend') == 'omlx':
        base = f'http://127.0.0.1:{profile["port"]}/v1'
    else:
        base = core.resolve_base_url(profile, ENV_KEY)
    configured = Path(config).expanduser()
    path = configured.resolve()
    original = path.read_bytes() if path.exists() else None
    source = original.decode('utf-8') if original is not None else '{}\n'
    updated = merge(source, profile, output_tokens, update, base, model_base_url, inherit)
    if updated == source:
        print(f'Already registered: {PROVIDER}/{profile["alias"]}')
        return
    print(''.join(difflib.unified_diff(
        source.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile=str(path), tofile=str(path))), end='')
    if dry_run:
        return
    backup = write_config(configured, original, updated)
    print(f'Registered: {PROVIDER}/{profile["alias"]}')
    if backup:
        print(f'Backup: {backup}')
