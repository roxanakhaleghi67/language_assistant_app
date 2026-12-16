# Changelog

## Unreleased

### Added
- Fallback for transformers v5, which removed the `text2text-generation` pipeline task: the
  corrector now runs the seq2seq model directly (`_Seq2SeqPipeline`), with tests for the fallback
  and for unrelated pipeline errors being re-raised.
- `Correction` frozen dataclass (`original`, `corrected`, `changed`) and
  `GrammarCorrector.correct_detailed()`. `correct()` keeps returning the corrected string.
- Validation for empty/invalid model names, non-string or null `generated_text` results and
  non-positive / non-integer `max_length`, each with a clear error.
- Command-line flags `--model` and `--json`; the CLI now uses `argparse` and has a testable
  `run(args, corrector=None)` entry point.
- `examples/offline_demo.py` and `examples/sample_output.txt`: stub-pipeline demo that runs with
  no transformers, PyTorch or weights. It shows one changed sentence and one unchanged sentence.
- Tests for the model-name constructor, detailed corrections, invalid backend output,
  `max_length` validation and the CLI (22 test cases in total).
- README rewritten to match the current package layout, with usage, CLI and demo sections.

### Changed
- The first positional argument of `GrammarCorrector` is now explicitly the model name; inject a
  pipeline with `corrector=...` instead. Keyword callers stay compatible.
- The pipeline prompt and returned text are trimmed consistently.
- Stale README project structure now lists the real package files.

### Earlier work in this unreleased cycle
- Injectable, lazily loaded pipeline so importing and testing never downloads weights.
- Input validation and unit tests with a fake pipeline.
