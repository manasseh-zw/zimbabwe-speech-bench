"""Command-line interface for the frozen ASR harness.

Model libraries are imported lazily inside ``probe`` and ``evaluate`` so
``zsb asr --help`` and data staging work in a lightweight environment.
"""

import argparse
import json
from pathlib import Path


def _load_settings(config_path, backend=None, batch_size=None):
    config = json.loads(Path(config_path).read_text())
    models = config.get("models") if isinstance(config, dict) else None
    if models is not None:
        if not backend:
            raise SystemExit("--backend is required with a multi-model config")
        matches = [model for model in models if model.get("backend") == backend]
        if len(matches) != 1:
            raise SystemExit(f"Unknown or ambiguous backend: {backend!r}")
        settings = dict(matches[0])
        for key in ("precision", "max_audio_seconds", "expected_gpu"):
            if key in config and key not in settings:
                settings[key] = config[key]
    elif isinstance(config, dict) and "backend" in config:
        settings = dict(config)
        if backend and backend != settings["backend"]:
            raise SystemExit(
                f"--backend {backend!r} does not match config backend {settings['backend']!r}"
            )
    else:
        raise ValueError("Config must define 'models' or a single 'backend'")

    if batch_size is not None:
        settings["batch_size"] = batch_size
    elif "batch_size" not in settings:
        batch_sizes = settings.get("batch_sizes")
        if isinstance(batch_sizes, list) and len(batch_sizes) == 1:
            settings["batch_size"] = batch_sizes[0]
        else:
            raise SystemExit("Config has no fixed batch_size; pass --batch-size")
    return settings


def build_parser(prog="zsb asr"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    stage = commands.add_parser(
        "stage", help="Download and verify the frozen ASR rows and embedded audio"
    )
    stage.add_argument("--root", required=True)

    evaluate = commands.add_parser(
        "evaluate", help="Run frozen test inference and save resumable predictions"
    )
    evaluate.add_argument("--root", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--backend")
    evaluate.add_argument("--batch-size", type=int)

    summarize = commands.add_parser(
        "summarize", help="Score complete predictions with the frozen contract"
    )
    summarize.add_argument("--root", required=True)
    summarize.add_argument("--output", required=True)

    probe = commands.add_parser("probe", help="Compare batch sizes on a development manifest")
    probe.add_argument("--manifest", required=True)
    probe.add_argument("--config", required=True)
    probe.add_argument("--output", required=True)
    return parser


def dispatch(args):
    if args.command == "stage":
        from .benchmark import stage_data

        print(json.dumps(stage_data(args.root), indent=2, ensure_ascii=False))
        return 0
    if args.command == "evaluate":
        from .benchmark import evaluate

        settings = _load_settings(args.config, args.backend, args.batch_size)

        def progress(value):
            print(json.dumps(value, ensure_ascii=False), flush=True)

        output = evaluate(args.root, args.output, settings, progress, lambda: None)
        print(json.dumps({"output": output}, ensure_ascii=False))
        return 0
    if args.command == "summarize":
        from .benchmark import summarize

        print(json.dumps(summarize(args.root, args.output), indent=2, ensure_ascii=False))
        return 0
    if args.command == "probe":
        from .probe import run

        print(json.dumps(run(args.manifest, args.config, args.output), indent=2))
        return 0
    raise ValueError(f"Unknown command {args.command!r}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    return dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
