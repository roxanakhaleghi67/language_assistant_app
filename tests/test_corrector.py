"""Tests for :class:`language_assistant_app.corrector.GrammarCorrector`."""

import json

import pytest

import main as cli
from language_assistant_app.corrector import (
    Correction,
    GrammarCorrector,
    _Seq2SeqPipeline,
)


class FakePipeline:
    def __init__(self, generated_text="He went to the store yesterday."):
        self.calls = []
        self.generated_text = generated_text

    def __call__(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return [{"generated_text": self.generated_text}]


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


def test_first_positional_argument_is_the_model_name():
    corrector = GrammarCorrector("custom/t5-grammar")
    assert corrector.model_name == "custom/t5-grammar"
    assert corrector._corrector is None


@pytest.mark.parametrize("bad_name", ["", "   ", None])
def test_invalid_model_name_is_rejected(bad_name):
    with pytest.raises(ValueError):
        GrammarCorrector(bad_name)


def test_correct_detailed_reports_a_changed_sentence_and_trims_input():
    fake = FakePipeline()
    result = GrammarCorrector(corrector=fake).correct_detailed("  He go to store yesterday  ")
    assert result == Correction(
        original="He go to store yesterday",
        corrected="He went to the store yesterday.",
        changed=True,
    )
    assert fake.calls[0][0] == "grammar: He go to store yesterday"


def test_correct_detailed_reports_an_unchanged_sentence():
    result = GrammarCorrector(corrector=FakePipeline("The report is ready.")).correct_detailed(
        "The report is ready."
    )
    assert result.changed is False
    assert result.original == result.corrected == "The report is ready."


@pytest.mark.parametrize(
    "bad_output",
    [[], "not-a-list", [{}], [{"generated_text": None}], [{"generated_text": 5}], None],
)
def test_unexpected_backend_output_is_rejected(bad_output):
    class BadPipeline:
        def __call__(self, prompt, **kwargs):
            return bad_output

    with pytest.raises(ValueError):
        GrammarCorrector(corrector=BadPipeline()).correct_detailed("hello")


@pytest.mark.parametrize("bad_max_length", [0, -5, "128", None])
def test_invalid_max_length_is_rejected(bad_max_length):
    with pytest.raises(ValueError):
        GrammarCorrector(corrector=FakePipeline()).correct_detailed("hello", max_length=bad_max_length)


def test_load_falls_back_when_text2text_pipeline_is_missing(monkeypatch):
    """transformers v5 removed the text2text-generation task (KeyError)."""
    import sys
    import types

    fake = types.ModuleType("transformers")

    def fake_pipeline(task, model=None):
        raise KeyError("The task text2text-generation has been removed from transformers.")

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def __call__(self, text, return_tensors=None, truncation=None):
            return {"input_ids": text}

        def decode(self, ids, skip_special_tokens=True):
            return "He went to the store yesterday."

    class FakeModel:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def eval(self):
            return self

        def generate(self, input_ids=None, max_length=128, do_sample=False):
            return [[1, 2, 3]]

    fake.pipeline = fake_pipeline
    fake.AutoTokenizer = FakeTokenizer
    fake.AutoModelForSeq2SeqLM = FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake)

    corrector = GrammarCorrector()
    result = corrector.correct_detailed("He go to store yesterday")
    assert result.corrected == "He went to the store yesterday."
    assert isinstance(corrector._corrector, _Seq2SeqPipeline)


def test_load_reraises_unrelated_pipeline_errors(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("transformers")

    def fake_pipeline(task, model=None):
        raise KeyError("model not found")

    fake.pipeline = fake_pipeline
    monkeypatch.setitem(sys.modules, "transformers", fake)

    with pytest.raises(KeyError):
        GrammarCorrector().correct_detailed("hello")


def test_cli_run_prints_json_and_uses_model_flag(capsys):
    args = cli.build_parser().parse_args(["He go to store", "--model", "small-t5", "--json"])
    assert args.model == "small-t5"
    assert args.json is True

    class StubCorrector:
        def correct_detailed(self, text):
            return Correction(original=text, corrected="He goes to the store.", changed=True)

    result = cli.run(args, corrector=StubCorrector())
    payload = json.loads(capsys.readouterr().out)
    assert result.changed is True
    assert payload == {
        "original": "He go to store",
        "corrected": "He goes to the store.",
        "changed": True,
    }
