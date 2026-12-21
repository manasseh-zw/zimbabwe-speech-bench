"""Unified CLI for the Zimbabwe Speech Bench ASR and TTS harnesses.

Model and cloud libraries are imported lazily by each suite so ``zsb --help``
works in a lightweight environment.
"""

import argparse
import sys


def build_parser():
    parser = argparse.ArgumentParser(
        prog="zsb",
        description="Zimbabwe Speech Bench: frozen ASR and TTS evaluation harnesses.",
    )
    commands = parser.add_subparsers(dest="suite", required=True)
    commands.add_parser(
        "asr",
        help="ASR harness: stage, evaluate, summarize, and development probes",
    )
    commands.add_parser(
        "tts",
        help="TTS harness: hydrate, synthesize, frozen-ASR, score, analyze, publish",
    )
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        build_parser().print_help()
        return 0
    suite, rest = argv[0], argv[1:]
    if suite == "asr":
        from .asr.cli import main as asr_main

        return asr_main(rest)
    if suite == "tts":
        from .tts.cli import main as tts_main

        return tts_main(rest)
    build_parser().parse_args([suite])
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
