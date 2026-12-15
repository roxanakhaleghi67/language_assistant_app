"""Offline smoke demo for the grammar corrector.

Runs the real ``GrammarCorrector`` class with an injected stub pipeline, so it
needs no transformers, no PyTorch and no model weights. The corrected sentences
below are fixed illustrative stub output, not real model output.

Run from the repository root:

    python examples/offline_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from language_assistant_app.corrector import GrammarCorrector  # noqa: E402

STUB_RESPONSES = {
    "grammar: He go to store yesterday": "He went to the store yesterday.",
    "grammar: The report is ready.": "The report is ready.",
}


class StubPipeline:
    """Stands in for the fine-tuned T5 pipeline; returns fixed rewritten text."""

    def __call__(self, prompt, **kwargs):
        return [{"generated_text": STUB_RESPONSES.get(prompt, prompt.replace("grammar: ", "", 1))}]


def main() -> None:
    corrector = GrammarCorrector(model_name="vennify/t5-base-grammar-correction", corrector=StubPipeline())
    print("Offline demo: injected stub pipeline, no weights downloaded.")
    print("Corrected sentences are illustrative stub output, not real model output.")
    print(f"model_name: {corrector.model_name}")
    for sentence in ("He go to store yesterday", "The report is ready."):
        result = corrector.correct_detailed(sentence)
        print("---")
        print(f"original: {result.original}")
        print(f"corrected: {result.corrected}")
        print(f"changed: {result.changed}")


if __name__ == "__main__":
    main()
