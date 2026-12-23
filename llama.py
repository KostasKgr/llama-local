#!/usr/bin/env python3
"""One interface for pinned local inference profiles."""
import argparse
import json
import shlex
import subprocess
import sys
from lib import cohere, core, omlx, opencode, pi, swap, strata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    swap_cmd = sub.add_parser('swap', help='Manage the on-demand llama-swap coordinator')
    swap_sub = swap_cmd.add_subparsers(dest='swap_action', required=True)
    for action in ('install', 'install-cohere', 'config', 'start', 'status', 'stop',
                   '_serve', '_cleanup', '_stop-cohere'):
        command = swap_sub.add_parser(action)
        if action in ('config', 'start'):
            command.add_argument('--with-mistral-nano', action='store_true',
                                 help='Expose Mistral 5 Nano on the existing Mac peer')
        if action in ('config', 'start', '_serve'):
            command.add_argument('--port', type=int, default=1235)
            command.add_argument('--backend-port', type=int, default=1236)
            command.add_argument('--windows-backend-port', type=int, default=1257)
            command.add_argument('--profiles', nargs='+', choices=swap.PROFILES)
            command.add_argument('--with-cohere', action='store_true', help=argparse.SUPPRESS)
        if action in ('_serve', '_cleanup'):
            command.add_argument('--token', required=True)
        if action == '_serve':
            command.add_argument('--run-dir', required=True)
        if action == '_stop-cohere':
            command.add_argument('--container', required=True)
    for action in ('install', 'verify', 'start', 'stop', 'status', 'smoke'):
        cmd = sub.add_parser(action)
        choices = (*core.PROFILES, *cohere.MODELS) if action == 'install' else core.PROFILES
        cmd.add_argument('profile', choices=choices, nargs='?' if action == 'status' else None)
        if action == 'start':
            cmd.add_argument('--dry-run', action='store_true')
            for key, cast in core.FIELDS.items():
                if key == 'kv_unified':
                    cmd.add_argument('--kv-unified', action=argparse.BooleanOptionalAction, default=None)
                else:
                    cmd.add_argument('--' + key.replace('_', '-'), type=cast)
    oc = sub.add_parser('opencode', help='Manage OpenCode model registration')
    oc_sub = oc.add_subparsers(dest='opencode_action', required=True)
    add = oc_sub.add_parser('add')
    add.add_argument('profile', choices=core.PROFILES)
    add.add_argument('--config', default='~/.config/opencode/opencode.jsonc')
    add.add_argument('--dry-run', action='store_true')
    add.add_argument('--update', action='store_true')
    for key in ('context', 'port', 'output-tokens'):
        add.add_argument('--' + key, type=int)
    pi_cmd = sub.add_parser('pi', help='Manage PI model registration')
    pi_sub = pi_cmd.add_subparsers(dest='pi_action', required=True)
    pi_add = pi_sub.add_parser('add')
    pi_add.add_argument('profile', choices=core.PROFILES)
    pi_add.add_argument('--config', default=pi.default_config())
    pi_add.add_argument('--dry-run', action='store_true')
    pi_add.add_argument('--update', action='store_true')
    pi_add.add_argument('--model-base-url', help='Override only this model transport; preserve the shared provider')
    for key in ('context', 'port', 'output-tokens'):
        pi_add.add_argument('--' + key, type=int)
    internal = sub.add_parser('_strata-serve', help=argparse.SUPPRESS)
    internal.add_argument('--profile-json', required=True)
    args = parser.parse_args()
    if args.action == '_strata-serve':
        profile = json.loads(args.profile_json)
        strata.validate(profile)
        strata.supervise(profile)
        return
    if args.action == 'swap':
        if args.swap_action in ('config', 'start', '_serve'):
            if args.with_cohere and args.profiles is not None and cohere.PROFILE not in args.profiles:
                args.profiles.append(cohere.PROFILE)
        if args.swap_action == 'config':
            print(swap.config(args.port, args.backend_port, args.windows_backend_port,
                              args.profiles, with_mistral_nano=args.with_mistral_nano), end='')
        elif args.swap_action == 'start':
            swap.start(args.port, args.backend_port, args.windows_backend_port, args.profiles,
                       with_mistral_nano=args.with_mistral_nano)
        elif args.swap_action == '_serve':
            swap.serve(args.token, args.run_dir, args.port, args.backend_port,
                       args.windows_backend_port, args.profiles)
        elif args.swap_action == '_cleanup':
            swap.cleanup(args.token)
        elif args.swap_action == '_stop-cohere':
            cohere.stop(args.container)
        elif args.swap_action == 'install-cohere':
            cohere.install(cohere.PROFILE)
        else:
            getattr(swap, args.swap_action)()
        return
    if args.action == 'pi':
        pi.add(args.profile, args.config, args.dry_run, args.update,
               args.context, args.port, args.output_tokens, args.model_base_url)
        return
    if args.action == 'opencode':
        opencode.add(args.profile, args.config, args.dry_run, args.update,
                     args.context, args.port, args.output_tokens)
        return
    if args.action == 'status':
        for name in [args.profile] if args.profile else core.PROFILES:
            p = core.load(name)
            active = core.scope_active(p)
            pending = p.get('backend') == 'strata' and strata.state(p).exists()
            print(name, 'active' if active else 'cleanup pending' if pending else 'inactive', 'port', p['port'])
        return
    if args.action == 'install':
        if args.profile in cohere.MODELS:
            cohere.install(args.profile)
        else:
            core.install(args.profile)
        return
    if args.action == 'verify':
        p = core.load(args.profile)
        if p.get('backend') == 'strata':
            strata.verify()
            return
        if p.get('backend') == 'omlx':
            omlx.verify(args.profile, p)
            print('All pinned artifacts verified')
            return
        root = core.artifact_root(p)
        for a in core.model_artifacts(args.profile, p):
            core.verify(root / 'models' / a['file'], a)
        for a in core.manifest('runtimes')[p['runtime']]:
            core.verify(root / 'downloads' / a['file'], a)
        print('All pinned artifacts verified')
        return
    if args.action == 'smoke':
        p = core.load(args.profile)
        script = 'omlx_smoke.py' if p.get('backend') == 'omlx' else 'smoke.py'
        subprocess.run([sys.executable, str(core.ROOT / 'experiments' / script), args.profile], check=True)
        return
    p = core.load(args.profile, {k: getattr(args, k, None) for k in core.FIELDS})
    if args.action == 'stop':
        core.stop(p)
    elif args.dry_run:
        print(json.dumps(p, indent=2))
        print(shlex.join(core.command(p)))
        if p.get('backend') == 'strata':
            print(json.dumps(strata.config(p, strata.root() / 'runs' / '<run-token>'), indent=2))
        if p.get('backend') == 'omlx':
            print(json.dumps(omlx.settings(p), indent=2))
    else:
        core.start(p)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
