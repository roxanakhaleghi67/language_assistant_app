"""Tests for :class:`language_assistant_app.corrector.GrammarCorrector`."""

import pytest

from language_assistant_app.corrector import GrammarCorrector


class FakePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return [{"generated_text": "He went to the store yesterday."}]


def test_correct_prefixes_with_grammar_and_returns_text():
    fake = FakePipeline()
    out = GrammarCorrector(corrector=fake).correct("He go to store yesterday")
    assert out == "He went to the store yesterday."
    assert fake.calls[0][0] == "grammar: He go to store yesterday"
    assert fake.calls[0][1]["do_sample"] is False


@pytest.mark.parametrize("bad", ["", "  ", None])
def test_invalid_text_is_rejected(bad):
    with pytest.raises(ValueError):
        GrammarCorrector(corrector=FakePipeline()).correct(bad)


def test_construction_is_lazy():
    assert GrammarCorrector()._corrector is None
