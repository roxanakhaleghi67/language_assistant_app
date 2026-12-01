"""English grammar correction with a fine-tuned T5 model.

The pipeline is loaded lazily and can be injected, so importing this module (and
testing the class) never downloads model weights.
"""

from __future__ import annotations

DEFAULT_MODEL = "vennify/t5-base-grammar-correction"


class GrammarCorrector:
    """Correct the grammar of an English sentence."""

    def __init__(self, corrector=None, model_name: str = DEFAULT_MODEL):
        self._corrector = corrector
        self.model_name = model_name

    def _load(self):
        if self._corrector is None:
            from transformers import pipeline

            self._corrector = pipeline("text2text-generation", model=self.model_name)
        return self._corrector

    def correct(self, text: str, max_length: int = 128) -> str:
        """Return the corrected text.

        Raises:
            ValueError: if ``text`` is not a non-empty string.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        result = self._load()("grammar: " + text.strip(), max_length=max_length, do_sample=False)
        return result[0]["generated_text"]
