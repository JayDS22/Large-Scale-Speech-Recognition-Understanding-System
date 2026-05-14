# MLCommons People's Speech

People's Speech is a 30,000+ hour, supervised English speech corpus
released by MLCommons. It is published on the Hugging Face Hub:

    https://huggingface.co/datasets/MLCommons/peoples_speech

This project loads it through the `datasets` library:

```python
from datasets import load_dataset

ds = load_dataset("MLCommons/peoples_speech", "clean", split="train", streaming=True)
```

## Configurations

`PeoplesSpeechLoader` forwards the config string unchanged. The dataset
publishes (at least) the following:

| Config        | Notes                                                  |
|---------------|--------------------------------------------------------|
| `clean`       | High-quality, alignment-validated subset. (Default.)   |
| `dirty`       | Wider distribution; noisier labels.                    |
| `clean_sa`    | `clean`, share-alike licensed clips only.              |
| `dirty_sa`    | `dirty`, share-alike licensed clips only.              |
| `microset`    | Small sanity-check slice for CI.                       |
| `test`        | Held-out test split.                                   |
| `validation`  | Held-out validation split.                             |

Set `DATASET_CONFIG` (env var) or pass `--config` on the CLI to switch.

## Streaming

`streaming=True` is the default. The loader iterates over the rows over
HTTPS instead of downloading the entire archive, which is what makes the
30k-hour scale tractable on a developer laptop. The first iteration of a
new config may still take a few seconds to negotiate range requests with
the Hub.

## Why People's Speech?

- Permissive licensing (CC-BY / CC-BY-SA) suitable for redistribution of
  fine-tuned model checkpoints.
- Realistic acoustic diversity (lectures, podcasts, government meetings,
  online courses) so WER numbers are representative of in-the-wild ASR.
- Already aligned with reference transcripts, so `evaluate` can compute
  WER/CER directly without alignment preprocessing.

## Authentication

The dataset is gated. After accepting the terms on the Hub once, run:

    huggingface-cli login

and the loader will pick up your token automatically.
