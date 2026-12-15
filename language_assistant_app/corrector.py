"""English grammar correction with a fine-tuned T5 model.

The pipeline is loaded lazily and can be injected, so importing this module (and
testing the class) never downloads model weights.

The first positional argument is the model name
(``GrammarCorrector("vennify/t5-base-grammar-correction")``). Use
:meth:`GrammarCorrector.correct_detailed` to get the original and corrected
text side by side; plain ``correct`` still returns just the corrected string.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MODEL = "vennify/t5-base-grammar-correction"


@dataclass(frozen=True)
class Correction:
    """Before/after view of one grammar correction."""

    original: str
    corrected: str
    changed: bool


class GrammarCorrector:
    """Correct the grammar of an English sentence."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, corrector=None):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self._corrector = corrector
        self.model_name = model_name

    def _load(self):
        if self._corrector is None:
            from transformers import pipeline

            self._corrector = pipeline("text2text-generation", model=self.model_name)
        return self._corrector

    def correct_detailed(self, text: str, max_length: int = 128) -> Correction:
        """Return a :class:`Correction` with the original and corrected text.

        Raises:
            ValueError: if ``text`` is not a non-empty string, ``max_length`` is
                not a positive integer, or the backend returns an unexpected
                result.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")

        original = text.strip()
        result = self._load()("grammar: " + original, max_length=max_length, do_sample=False)
        if (
            not isinstance(result, list)
            or not result
            or not isinstance(result[0], dict)
            or not isinstance(result[0].get("generated_text"), str)
        ):
            raise ValueError("grammar backend returned an unexpected result")

        corrected = result[0]["generated_text"].strip()
        return Correction(original=original, corrected=corrected, changed=corrected != original)

    def correct(self, text: str, max_length: int = 128) -> str:
        """Return the corrected text."""
        return self.correct_detailed(text, max_length=max_length).corrected
