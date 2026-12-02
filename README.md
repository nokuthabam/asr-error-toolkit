# ASR Error Toolkit
[![codecov](https://codecov.io/gh/nokuthabam/asr-error-toolkit/graph/badge.svg?token=62XFXXU1WE)](https://codecov.io/gh/nokuthabam/asr-error-toolkit)

A lightweight Python toolkit for evaluating Automatic Speech Recognition (ASR) output through transcript normalisation, Word Error Rate (WER), Character Error Rate (CER), and word-level error alignment.

The project aims to make ASR evaluation more transparent by helping developers and researchers understand not only how accurately a model transcribes speech, but also where recognition errors occur.

It is particularly motivated by research into low-resource African languages, although the toolkit is designed for general ASR evaluation.

## Features

The toolkit currently supports:

* **Transcript normalisation:** Unicode NFC normalisation, case folding, punctuation handling, and whitespace standardisation.
* **Word Error Rate (WER):** Calculates word-level transcription error rates.
* **Character Error Rate (CER):** Calculates character-level transcription error rates.
* **Word alignment:** Identifies correct matches, substitutions, deletions, and insertions using JiWER.
* **Automated testing:** Unit tests developed with pytest.
* **Continuous integration:** Automated testing through GitHub Actions.
* **Code coverage:** Coverage reporting using pytest-cov.

Multiword substitution spans are currently represented as grouped entries rather than individual word substitutions.

## Technology Stack

* Python 3.12
* JiWER
* pytest
* pytest-cov
* GitHub Actions

## Project Structure

```text
asr-error-toolkit/
├── .github/
│   └── workflows/
│       └── tests.yml
├── asr_error_toolkit/
│   ├── __init__.py
│   ├── normalisation.py
│   ├── metrics.py
│   └── alignment.py
├── tests/
│   ├── test_normalisation.py
│   ├── test_metrics.py
│   └── test_alignment.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/nokuthabam/asr-error-toolkit.git
cd asr-error-toolkit
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Python 3.12 is the development and testing version.

## Usage

### 1. Transcript Normalisation

Normalise transcripts before evaluation:

```python
from asr_error_toolkit.normalisation import normalise_text

text = "Molo, UNJANI?"

normalised = normalise_text(text)

print(normalised)
```

Output:

```text
molo unjani
```

### 2. Word Error Rate

Calculate WER between a reference transcript and an ASR prediction:

```python
from asr_error_toolkit.metrics import calculate_wer

reference = "molo unjani"
hypothesis = "molo njani"

score = calculate_wer(reference, hypothesis)

print(f"WER: {score:.2%}")
```

Output:

```text
WER: 50.00%
```

WER is calculated as:

$$
WER = \frac{S + D + I}{N}
$$

Where:

* **S:** Substitutions
* **D:** Deletions
* **I:** Insertions
* **N:** Number of words in the reference transcript

### 3. Character Error Rate

Calculate character-level transcription errors:

```python
from asr_error_toolkit.metrics import calculate_cer

reference = "molo"
hypothesis = "mola"

score = calculate_cer(reference, hypothesis)

print(f"CER: {score:.2%}")
```

Output:

```text
CER: 25.00%
```

### 4. Word-Level Error Alignment

Inspect the differences between reference and predicted transcripts:

```python
from asr_error_toolkit.alignment import align_transcripts

reference = "molo unjani namhlanje"
hypothesis = "molo namhlanje"

results = align_transcripts(reference, hypothesis)

for result in results:
    print(result)
```

Output:

```python
{'reference': 'molo', 'hypothesis': 'molo', 'operation': 'equal'}
{'reference': 'unjani', 'hypothesis': '', 'operation': 'delete'}
{'reference': 'namhlanje', 'hypothesis': 'namhlanje', 'operation': 'equal'}
```

The supported alignment operations are:

| Operation    | Description                                      |
| ------------ | ------------------------------------------------ |
| `equal`      | Reference and hypothesis tokens match.           |
| `substitute` | The hypothesis contains different text.          |
| `delete`     | A reference word is missing from the hypothesis. |
| `insert`     | The hypothesis contains an additional word.      |

## Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Generate a test coverage report:

```bash
python -m pytest --cov=asr_error_toolkit --cov-report=term-missing
```

The GitHub Actions workflow also runs automated tests when changes are pushed or pull requests are opened.

## Current Limitations

* The toolkit currently evaluates individual reference–hypothesis pairs rather than complete datasets.
* Transcript normalisation follows a fixed policy rather than configurable language-specific rules.
* Multiword substitutions are grouped into alignment spans.
* Empty reference transcripts are rejected.
* CSV input, batch evaluation, and report generation are not yet implemented.

## Planned Improvements

Future development may include:

* CSV-based transcript evaluation.
* Batch WER and CER calculation.
* Detailed error reports and CSV exports.
* Configurable text normalisation.
* Corpus-level evaluation.
* Phonetic error analysis.
* Visualisation of recurring recognition errors.

## Research Motivation

This toolkit is inspired by ongoing research into automatic speech recognition for low-resource African languages, particularly the Nguni language family.

ASR evaluation commonly relies on aggregate metrics such as WER and CER. Although useful, these metrics do not independently explain the linguistic or phonetic patterns underlying recognition errors.

By combining error metrics with transcript alignment and, eventually, phonetic analysis, the project aims to support more detailed investigations into ASR performance.

The toolkit is developed independently of private research repositories and does not contain restricted research datasets or model weights.

## Project Status

**Active development — early version**

Core transcript normalisation, WER/CER evaluation, and basic word alignment have been implemented.

Additional evaluation and reporting capabilities are planned.

## Hierarchical Linguistic Error Analysis

The toolkit provides structured, model-independent analysis
of automatic speech recognition errors at multiple levels.

Unlike conventional WER and CER calculations alone,
hierarchical analysis exposes individual word alignments
and character-level edit operations within each aligned word.

Analysis operates directly on reference and hypothesis
transcripts. Audio files, trained ASR models and GPU
resources are not required.

### Supported functionality

- Standard Word Error Rate (WER).
- Standard Character Error Rate (CER).
- Character Error Rate excluding ASCII spaces.
- Individual word-level alignment.
- Utterance-level character alignment.
- Nested character alignment within individual words.
- Substitution, deletion, insertion and hit counts.
- Reference and hypothesis token indices.
- Generic sequence alignment for arbitrary linguistic tokens.
- Configurable transcript normalisation.
- Structured, serialisable analysis results.
- Explicit handling of empty reference and hypothesis sequences.

### Quick start

```python
from asr_error_toolkit.analysis import analyse_transcripts

result = analyse_transcripts(
    "Umlando omningi wezindawo.",
    "Mlando omningi wezindawo.",
    profile="honours_v1",
)

print(f"WER: {result.wer:.2%}")
print(f"CER: {result.cer:.2%}")
print(f"CER without spaces: {result.cer_no_spaces:.2%}")
```

Expected output:

```text
WER: 33.33%
CER: 4.00%
CER without spaces: 4.35%
```

### Individual word analysis

Each word alignment contains its own character analysis.

```python
for detail in result.word_details:
    print(
        detail.reference,
        detail.hypothesis,
        detail.word_alignment.operation,
        detail.cer,
    )
```

| Reference | Hypothesis | Operation | Nested CER |
| --- | --- | --- | --- |
| umlando | mlando | substitute | 14.29% |
| omningi | omningi | equal | 0.00% |
| wezindawo | wezindawo | equal | 0.00% |

Individual character operations can also be inspected:

```python
for detail in result.word_details:
    for step in detail.character_analysis.alignment:
        if step.operation != "equal":
            print(
                step.reference,
                step.hypothesis,
                step.operation,
                step.reference_index,
                step.hypothesis_index,
            )
```

In this example, the word substitution `umlando -> mlando`
contains a single character deletion: the initial `u`.

Word indices refer to positions in the tokenised transcript.
Character indices within nested analysis are local to the
corresponding word. Indices are zero-based.

### Normalisation profiles

| Profile | Behaviour |
| --- | --- |
| `default` | Unicode NFKC normalisation, case folding, punctuation replacement and whitespace normalisation. |
| `honours_v1` | NFC normalisation, lowercasing, annotation removal, selected punctuation replacement and whitespace normalisation. |
| `pre_normalised` | Preserves input transcripts without applying text normalisation. |

The default profile maintains compatibility with the
toolkit's existing normalisation behaviour.

The `honours_v1` profile reproduces the normalisation
policy used by the associated Master's ASR inference
pipeline. It is based on the earlier Honours research
pipeline, with additional NFC normalisation.

Use `pre_normalised` when transcripts have already been
normalised according to the required evaluation protocol.

The `honours_v1` profile is intended for orthographic
transcripts, not phonetic transcription. Its punctuation
policy may remove symbols that carry phonetic meaning.

### Generic sequence analysis

The alignment engine accepts arbitrary token sequences,
rather than being restricted to words or characters.

```python
from asr_error_toolkit.analysis import analyse_sequence

result = analyse_sequence(
    ["ngi", "ya", "ba", "thand", "a"],
    ["ngi", "ya", "m", "thand", "a"],
)

print(result.counts.substitutions)
print(result.error_rate)
```

Expected output:

```text
1
0.2
```

The supplied tokens are illustrative morphological units.
Automatic morphological segmentation is not currently
implemented.

Externally supplied phoneme tokens can also be analysed:

```python
result = analyse_sequence(
    ["t\u02b0", "a"],
    ["t", "a"],
)

print(result.counts.substitutions)
```

Multi-character tokens are treated as atomic units.

### Character analysis

```python
from asr_error_toolkit.analysis import analyse_characters

result = analyse_characters(
    "kwazulu natal",
    "kwazulunatal",
    include_spaces=False,
)

print(result.error_rate)
```

Expected output:

```text
0.0
```

Character analysis operates on Unicode code points,
not extended grapheme clusters or phonemes.

When `include_spaces=False`, only ASCII space characters
are removed. Other whitespace characters are preserved.

Low-level sequence, character and word analysis functions
do not apply transcript normalisation automatically.

### Standard metrics and deterministic alignments

The toolkit distinguishes between:

1. Standard metric counts obtained using JiWER.
2. Deterministic token-level Levenshtein alignments used
   for detailed linguistic error analysis.

The deterministic alignment engine uses unit-cost edit
operations and prioritises diagonal operations, followed
by deletions and insertions, during backtracking.

Multiple equally optimal alignments can have different
substitution, deletion and insertion distributions.

For consistently tokenised transcripts, these alignments
produce the same minimum edit distance and reference
denominator, but individual operation counts may differ.

The public `wer`, `cer` and `cer_no_spaces` properties
are calculated from the standard JiWER counts.

Under the `pre_normalised` profile, unusual whitespace
may produce differences between JiWER tokenisation and
the toolkit's linguistic tokenisation.

### Error rate conventions

```text
Error rate = (substitutions + deletions + insertions)
             / reference units
```

Error rates are represented as fractions.
A value of `0.25` represents a 25% error rate.

Error rates can exceed 100% when the number of errors
exceeds the number of reference units.

If the reference contains no units, the error rate
is undefined and represented by `None`.

Insertion counts are retained even when the error
rate is undefined.

A deleted word has a nested CER of 100%.
An inserted word has an undefined nested CER because
there are no reference characters.

These conventions apply to the hierarchical analysis API.
The legacy metric functions reject empty references.

### Serialisation

Analysis results are represented by structured dataclasses.

```python
import json

from dataclasses import asdict
from asr_error_toolkit.analysis import analyse_transcripts

result = analyse_transcripts("umlando", "mlando")

payload = asdict(result)

payload["wer"] = result.wer
payload["cer"] = result.cer
payload["cer_no_spaces"] = result.cer_no_spaces

print(
    json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
)
```

Computed properties are not included automatically
by `dataclasses.asdict`. Error rates must therefore
be added explicitly when required in exported data.

### Current limitations

Standard word alignment does not distinguish word
boundary mergers, splits or boundary displacement
from ordinary word-level edit operations.

For example:

```text
Reference:  kwazulu natal
Hypothesis: kwazulunatal
```

The standard WER is 100%, while CER excluding spaces
is 0%.

Nested word-level character errors may therefore
overstate character changes when word boundaries
differ between transcripts.

Nested character error counts should not be summed
and interpreted as standard utterance-level CER.

Character edit operations are orthographic observations.
They do not independently establish phonological,
morphological or acoustic errors.

Automatic morphological segmentation, grapheme-to-phoneme
conversion, acoustic phonetic analysis, segmentation-aware
alignment and corpus-level reporting are not yet implemented.

The generic alignment engine uses quadratic time and
memory in the lengths of the two input sequences.

### Validation

The hierarchical analysis implementation has been
validated using conventional unit tests, property-based
tests and actual ASR predictions.

At the completion of this development phase:

- 285 automated tests passed.
- Overall statement coverage reached 99%.
- The analysis engine and analysis data models each
  achieved 100% statement coverage.
- Independent edit-distance verification was performed
  using RapidFuzz.
- 474 additional validation checks passed across 15
  saved isiZulu ASR predictions from NCHLT, Lwazi and
  Swivuriso.

The real-world validation reproduced the saved
normalised transcripts, standard edit-operation counts
and reconstructed aggregate evaluation metrics.

The 15 predictions were selected for pipeline validation
and do not constitute a representative model evaluation.

The associated validation checks were executed locally
and are distinct from the automated regression suite.

### Running the tests

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the full test suite:

```bash
python -m pytest -v
```

Run the test suite with statement coverage:

```bash
python -m pytest -v --cov=asr_error_toolkit --cov-report=term-missing
```
