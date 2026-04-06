# Embed-KCPD Text Segmentation

Embed-KCPD is an implementation of the paper [*Unsupervised Text Segmentation via Kernel Change-Point Detection on Sentence Embeddings*](https://arxiv.org/pdf/2601.18788). The project reproduces the core segmentation pipeline, supports multiple embedding backends, and provides both a single-run evaluation entrypoint and a list-based experiment runner for paper-style sweeps.

## Paper

- Paper PDF: <https://arxiv.org/pdf/2601.18788>
- Task: unsupervised text segmentation on the Choi and Wiki-50 benchmarks
- Metrics: Pk and WindowDiff

## Highlights

- Exact Embed-KCPD segmentation pipeline with PELT optimization
- Sentence-level inputs preserved end-to-end to avoid index drift
- Multiple embedding families supported through a unified model registry
- List-based experiment sweeps for datasets, models, kernels, penalties, and document limits
- Reproducible outputs saved under `results/`

## Supported Models

The project exposes four model families that can be used in `main.py` and `scripts/run.py`.

| Alias | Display Name | Backend | Actual Model |
| --- | --- | --- | --- |
| `sbert` | `Embed-KCPD (sBERT)` | Sentence-Transformers | `sentence-transformers/all-MiniLM-L6-v2` |
| `mpnet` | `Embed-KCPD (MPNet)` | Sentence-Transformers | `sentence-transformers/all-mpnet-base-v2` |
| `roberta` | `Embed-KCPD (RoBERTa)` | Sentence-Transformers | `sentence-transformers/all-distilroberta-v1` |
| `text-embedding-3-small` | `Embed-KCPD (text-embedding-3-small)` | OpenAI API | `text-embedding-3-small` |

## Project Structure

```text
.
├── data/
├── results/
├── scripts/
│   └── run.py
├── src/
│   ├── dataset.py
│   ├── embedding.py
│   ├── evaluate.py
│   └── main.py
├── command.txt
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.10+
- `uv`
- Internet access for downloading sentence-transformer checkpoints on first run
- `OPENAI_API_KEY` if you want to use `text-embedding-3-small`
- Hardware: Models ran on RTX 5060 8GB, but just using only 3GB in VRAM

## Installation

```bash
uv sync
```

If you want to use the OpenAI embedding backend, set your API key before running:

```bash
export OPENAI_API_KEY="your-key-here"
```

## Quick Start

### Single evaluation

Run one dataset/configuration with the `src/main.py` entrypoint:

```bash
uv run python src/main.py --dataset choi --model mpnet --kernel cosine --C 0.088 --num_docs 200
```

Example with RoBERTa:

```bash
uv run python src/main.py --dataset choi --model roberta --kernel cosine --C 0.088 --num_docs 20
```

### Paper-style sweep

Run a list-based sweep across multiple datasets, models, kernels, penalties, and document limits:

```bash
uv run python scripts/run.py \
  --datasets choi wiki50 \
  --models sbert mpnet roberta text-embedding-3-small \
  --kernels cosine rbf \
  --Cs 0.088 0.06 \
  --num_docs 700 50 \
  --min_sizes 2
```

If `OPENAI_API_KEY` is not set, the runner will skip `text-embedding-3-small` configs and continue with the local models.

## CLI Reference

### `src/main.py`

Single-run evaluation with one dataset and one model configuration.

Key options:

- `--dataset`: `choi` or `wiki50`
- `--data_path`: dataset file or directory
- `--model`: `sbert`, `mpnet`, `roberta`, `text-embedding-3-small`, or a direct model id
- `--kernel`: `cosine` or `rbf`
- `--C`: penalty coefficient
- `--num_docs`: number of documents to evaluate
- `--min_size`: minimum segment length for PELT

### `scripts/run.py`

List-based sweep runner for multiple configurations.

Key options:

- `--datasets`: list of datasets to evaluate
- `--data_paths`: list of custom paths aligned with `--datasets`
- `--models`: list of model aliases or ids
- `--kernels`: list of kernels
- `--Cs`: list of penalty values aligned with `--kernels`
- `--num_docs`: list of document limits aligned with `--datasets`
- `--min_sizes`: list of PELT minimum sizes aligned with `--kernels`

## Outputs

The sweep runner writes the following files to `results/`:

- `results/table1_choi.csv`
- `results/table2_wiki50.csv`
- `results/full_results.csv`

## Notes

- The project keeps sentence boundaries intact from dataset loading to evaluation to avoid index mismatch.
- `text-embedding-3-small` is implemented through the OpenAI embeddings API, not through Sentence-Transformers.
- `tabulate` is required for markdown table rendering via `pandas.DataFrame.to_markdown()`.

## Citation

If you use this project, please cite the original paper:

```bibtex
@misc{jia2026unsupervised,
  title={Unsupervised Text Segmentation via Kernel Change-Point Detection on Sentence Embeddings},
  author={Jia, ... and Diaz-Rodriguez, ...},
  year={2026},
  eprint={2601.18788},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/pdf/2601.18788}
}
```
