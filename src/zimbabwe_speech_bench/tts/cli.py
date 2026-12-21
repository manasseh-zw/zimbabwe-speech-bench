#!/usr/bin/env python3
"""Command-line entry point for the Zimbabwe Speech Bench TTS harness.

Stages are intentionally separate so the SkyPilot job can invoke each system
with the virtual environment that actually has its dependencies installed.
Every stage writes under ``--root`` and leaves the immutable dataset alone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import analyze as analyze_stage
from . import inzwa as inzwa_stage
from . import publish as publish_stage
from . import release as release_stage
from . import score as score_stage
from . import synthesize as synthesize_stage
from .protocol import BOOTSTRAP_REPLICATES, RELEASE
from .systems import clone_row, list_systems, plan_generation, prompt_rows


def default_root() -> str:
    run_id = os.environ.get('RUN_ID') or 'local'
    return (os.environ.get('ZSB_TTS_ROOT') or os.environ.get('ZIM_TTS_ROOT')
            or f'/home/ubuntu/zimbabwe-speech-bench/tts/{run_id}')


def _print_json(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def _publisher(root: Path):
    def publish():
        return publish_stage.publish_run(
            root, include_audio=True, include_inputs=False, status=print)
    return publish


def build_parser(prog: str = 'zsb tts') -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    def add_root(p):
        p.add_argument('--root', type=Path, default=Path(default_root()))

    hydrate = sub.add_parser(
        'hydrate', help='Download/verify release assets and build gold/smoke files')
    add_root(hydrate)

    plan = sub.add_parser('plan', help='Print pure preflight synthesis plans')
    add_root(plan)
    plan.add_argument('--system', choices=list_systems())
    plan.add_argument('--smoke', action='store_true')

    synth = sub.add_parser('synthesize', help='Run one system TTS synthesis')
    add_root(synth)
    synth.add_argument('--system', choices=list_systems(), required=True)
    synth.add_argument('--smoke', action='store_true')
    synth.add_argument('--publish', action='store_true')

    asr = sub.add_parser('asr', help='Run frozen Inzwa ASR on one target')
    add_root(asr)
    asr.add_argument(
        '--target', required=True,
        help="A system name (from the registry) or 'human'")
    asr.add_argument('--smoke', action='store_true')
    asr.add_argument('--publish', action='store_true')

    score = sub.add_parser('score', help='Run frozen benchmark score.py on one target')
    add_root(score)
    score.add_argument('--target', required=True)
    score.add_argument('--smoke', action='store_true')
    score.add_argument('--force', action='store_true')
    score.add_argument('--publish', action='store_true')

    analysis = sub.add_parser(
        'analyze', help='Paired bootstrap analysis over predictions')
    add_root(analysis)
    analysis.add_argument('--smoke', action='store_true')
    analysis.add_argument('--replicates', type=int, default=BOOTSTRAP_REPLICATES)
    analysis.add_argument('--force', action='store_true')
    analysis.add_argument('--publish', action='store_true')

    publish = sub.add_parser('publish', help='Upload changed run artifacts to S3')
    add_root(publish)
    publish.add_argument('--bucket')
    publish.add_argument('--prefix')
    publish.add_argument('--no-audio', action='store_true')
    publish.add_argument('--include-inputs', action='store_true')
    publish.add_argument('--force', action='store_true')

    status = sub.add_parser('status', help='Write STATUS.json for a stage')
    add_root(status)
    status.add_argument('--phase', required=True)
    status.add_argument('--message')
    status.add_argument('--extra', help='Optional JSON object merged into STATUS.json')
    return parser


def _target(args) -> str | None:
    return getattr(args, 'system', None) or getattr(args, 'target', None)


def dispatch(args) -> int:
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    command = args.command

    if command == 'hydrate':
        publish_stage.write_status(root, 'hydrate_start')
        receipt = release_stage.hydrate(
            root,
            status=lambda event, **fields: print(
                json.dumps({'event': event, **fields}, ensure_ascii=False),
                flush=True),
        )
        publish_stage.write_status(
            root, 'hydrated', gold_tts=receipt['rows']['gold_tts'],
            gold_human=receipt['rows']['gold_human'], release=RELEASE)
        _print_json({
            'event': 'hydrate_complete',
            'rows': receipt['rows'],
            'audio_rows': receipt['audio_rows'],
            'ready_sha256': receipt['ready_sha256'],
        })
        return 0

    if command == 'plan':
        gold_tts, _ = release_stage.load_gold(root, args.smoke)
        prompts = prompt_rows(gold_tts)
        clone = clone_row(gold_tts)
        names = [args.system] if args.system else list(list_systems())
        payload = {'prompts': len(prompts), 'clone_reference': clone['id'], 'systems': {}}
        for system in names:
            plan = plan_generation(system, prompts, os.environ)
            payload['systems'][system] = {
                'display_name': plan['display_name'],
                'blocked': plan['blocked'],
                'higgs_configuration': plan['higgs_configuration'],
                'counts': plan['counts'],
                'by_config': plan['by_config'],
                'supported_languages': plan['spec']['supported_languages'],
            }
        _print_json(payload)
        return 0

    if command == 'synthesize':
        publish_stage.write_status(
            root, 'synthesis_start', system=args.system, smoke=args.smoke)
        summary = synthesize_stage.run(
            root, args.system, smoke=args.smoke,
            publish_fn=_publisher(root) if args.publish else None,
            progress=print,
        )
        publish_stage.write_status(
            root, 'synthesis_complete', system=args.system, smoke=args.smoke,
            by_status=summary['by_status'], by_config=summary['by_config'])
        _print_json(summary)
        return 0

    if command == 'asr':
        publish_stage.write_status(
            root, 'asr_start', target=args.target, smoke=args.smoke)
        summary = inzwa_stage.run(
            root, args.target, smoke=args.smoke,
            publish_fn=_publisher(root) if args.publish else None,
            progress=print,
        )
        publish_stage.write_status(
            root, 'asr_complete', target=args.target, smoke=args.smoke,
            by_status=summary['by_status'], failures=summary['failures'])
        return 0

    if command == 'score':
        publish_stage.write_status(
            root, 'score_start', target=args.target, smoke=args.smoke)
        result = score_stage.score_target(
            root, args.target, smoke=args.smoke, force=args.force, progress=print)
        if args.publish:
            publish_stage.publish_run(
                root, include_audio=True, include_inputs=False, status=print)
        publish_stage.write_status(
            root, 'score_complete', target=args.target, smoke=args.smoke,
            per_config={
                config: values.get('wer')
                for config, values in result['metrics'].get('per_config', {}).items()
            })
        return 0

    if command == 'analyze':
        publish_stage.write_status(
            root, 'analysis_start', smoke=args.smoke, replicates=args.replicates)
        analyze_stage.run(
            root, smoke=args.smoke, replicates=args.replicates,
            force=args.force, progress=print,
        )
        if args.publish:
            publish_stage.publish_run(
                root, include_audio=True, include_inputs=False, status=print)
        publish_stage.write_status(
            root, 'analysis_complete', smoke=args.smoke,
            replicates=args.replicates,
            output='smoke/analysis.json' if args.smoke else 'analysis.json')
        return 0

    if command == 'publish':
        summary = publish_stage.publish_run(
            root, bucket=args.bucket, prefix=args.prefix,
            include_audio=not args.no_audio,
            include_inputs=args.include_inputs,
            force=args.force, status=print,
        )
        _print_json(summary)
        return 0

    if command == 'status':
        extra = json.loads(args.extra) if args.extra else {}
        if args.message is not None:
            extra['message'] = args.message
        payload = publish_stage.write_status(root, args.phase, **extra)
        _print_json(payload)
        return 0

    raise ValueError(f'Unknown command {command!r}')


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.root)
    try:
        return dispatch(args)
    except Exception as exc:
        if args.command != 'status':
            try:
                publish_stage.write_failure(root, args.command, _target(args), exc)
            except Exception as failure_exc:
                print(f'warning: could not write failure receipt: {failure_exc}',
                      file=sys.stderr)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
