# Grammar Corrector

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Correct English grammar in informal or spoken text using a fine-tuned transformer model
(`vennify/t5-base-grammar-correction`).

## Features

- Wraps the `vennify/t5-base-grammar-correction` sequence-to-sequence model
- Works with both transformers 4.x (the `text2text-generation` pipeline) and transformers 5.x,
  where that pipeline task was removed (falls back to running the seq2seq model directly)
- Accepts a plain string and returns the corrected string, or a typed `Correction`
  (`original`, `corrected`, `changed`) from `correct_detailed`
- Deterministic output (greedy decoding, no sampling)
- Loads the pipeline lazily on the first correction, and accepts an injected pipeline for tests
- Validates the input text, `max_length` and the backend result with clear errors
- Command-line interface with `--model` and `--json`
- Offline demo and tests that need no transformers, no PyTorch and no model weights

## Requirements

- Python 3.9 or newer
- `transformers` and PyTorch (`torch`) as the backend, both pinned in `requirements.txt`
- `sentencepiece`
- An internet connection on the first run, to download the model weights

## Installation

```bash
pip install -r requirements.txt
```

## Usage

The first positional argument of `GrammarCorrector` is the **model name** (default
`vennify/t5-base-grammar-correction`). Nothing is downloaded until the first correction.

```python
from language_assistant_app.corrector import GrammarCorrector

corrector = GrammarCorrector()
print(corrector.correct("He go to store yesterday"))
# He went to the store yesterday.

result = corrector.correct_detailed("  He go to store yesterday  ")
print(result.original)    # He go to store yesterday   (trimmed input)
print(result.corrected)   # He went to the store yesterday.
print(result.changed)     # True (False when the grammar was already fine)

custom = GrammarCorrector("vennify/t5-base-grammar-correction")
```

The input is trimmed and prefixed with `grammar:` internally, and the returned text is stripped.
The first call downloads the model, so it may take a moment. `max_length` defaults to 128 and must
be a positive integer.

### Command line

```bash
python main.py "He go to store yesterday"
python main.py "He go to store yesterday" --model vennify/t5-base-grammar-correction --json
```

`--json` prints an object with `original`, `corrected` and `changed`. Without it, only the
corrected sentence is printed.

### Quick offline demo (no model download)

```bash
python examples/offline_demo.py
```

It uses an injected stub pipeline to exercise the real `GrammarCorrector` class. Saved output is in
[`examples/sample_output.txt`](examples/sample_output.txt):

```text
Offline demo: injected stub pipeline, no weights downloaded.
Corrected sentences are illustrative stub output, not real model output.
model_name: vennify/t5-base-grammar-correction
---
original: He go to store yesterday
corrected: He went to the store yesterday.
changed: True
---
original: The report is ready.
corrected: The report is ready.
changed: False
```

The corrected sentences there are fixed stub values, not real model output.

## Project Structure

```text
language_assistant_app/
├── language_assistant_app/
│   ├── __init__.py
│   └── corrector.py       # Correction dataclass and GrammarCorrector
├── examples/
│   ├── offline_demo.py    # stub-pipeline demo, no weights needed
│   └── sample_output.txt
├── tests/
│   └── test_corrector.py  # unit tests with a fake pipeline
├── main.py                # CLI: text, --model, --json
├── conftest.py
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

## Tests

The tests inject a fake pipeline, so they run without downloading any weights:

```bash
pip install pytest
pytest -q
```

## License

This project is released under the **MIT License**.

## Author

**Roxana Khaleghi**
