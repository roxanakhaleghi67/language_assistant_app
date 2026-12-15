"""Command-line usage for the grammar corrector.

Run:  python main.py "He go to store yesterday"
      python main.py "He go to store yesterday" --model vennify/t5-base-grammar-correction --json
"""

from __future__ import annotations

import argparse
import json

from language_assistant_app.corrector import (
    DEFAULT_MODEL,
    Correction,
    GrammarCorrector,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Correct English grammar in a sentence.")
    parser.add_argument("text", help="Sentence or phrase to correct")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Sequence-to-sequence model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--json", action="store_true", help="Print before/after as JSON")
    return parser


def run(args: argparse.Namespace, corrector=None) -> Correction:
    if corrector is None:
        corrector = GrammarCorrector(args.model)
    result = corrector.correct_detailed(args.text)
    if args.json:
        print(
            json.dumps(
                {
                    "original": result.original,
                    "corrected": result.corrected,
                    "changed": result.changed,
                }
            )
        )
    else:
        print(result.corrected)
    return result


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
