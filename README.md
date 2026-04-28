# Dataset Generator

Generate an instruction-tuning dataset from a PDF using a local OpenAI-compatible model. The script:

- extracts text with PyMuPDF
- splits the document into chunks
- asks a local LLM to create question-answer pairs
- writes the result as JSONL in a conversation format suitable for SFT training
- saves each run to a timestamped file based on the source PDF name

The default setup targets a local MLX server, but any OpenAI-compatible endpoint should work with small config changes.

## Requirements

1. Install dependencies:

   ```bash
   pip install PyMuPDF openai
   ```

2. Run an OpenAI-compatible local server.

   By default, `generate_dataset.py` uses:

   - `base_url = http://127.0.0.1:8080/v1`
   - `MODEL_NAME = froggeric/Qwen3.6-27B-Uncensored-Heretic-v2-MLX-8bit`

   If you use vLLM, LM Studio, Ollama, text-generation-webui, or another backend, update `base_url` and `MODEL_NAME` in `generate_dataset.py`.

## Quick Start

Run the script with a PDF path:

```bash
python generate_dataset.py path/to/book.pdf
```

Default behavior:

- chunking mode: `ai`
- questions per chunk: `1` to `5`
- completion token cap: `1500`
- output file: `outputs/<pdf-name>_YYYYMMDD_HHMMSS.jsonl`

## Examples

Generate a dataset with the defaults:

```bash
python generate_dataset.py book.pdf
```

Use fixed-size chunks and a custom output file:

```bash
python generate_dataset.py book.pdf --mode fixed --words 300 --output custom_dataset.jsonl
```

Write auto-named files into a different folder:

```bash
python generate_dataset.py book.pdf --output-dir runs
```

Allow longer completions and slightly tighter QA counts:

```bash
python generate_dataset.py book.pdf --min-q 2 --max-q 4 --max-tokens 2500 --max-retries 5
```

## Command-Line Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `pdf_path` | Required path to the input PDF file. | N/A |
| `--mode` | Chunking mode: `page` for one chunk per page, `fixed` for fixed word-count chunks, or `ai` for paragraph-based semantic grouping. | `ai` |
| `--words` | Word count per chunk when using `--mode fixed`. | `500` |
| `--output` | Explicit output JSONL path. When set, this overrides automatic file naming. | None |
| `--output-dir` | Folder for auto-generated output files named from the PDF stem and timestamp. | `outputs` |
| `--min-q` | Minimum number of QA pairs to generate for a useful chunk. | `1` |
| `--max-q` | Maximum number of QA pairs to generate for a useful chunk. | `5` |
| `--max-tokens` | Maximum completion tokens allowed for each model response. | `1500` |
| `--max-retries` | Retry count when the model response cannot be parsed as valid JSON. | `3` |

## Generated Files

If you do not pass `--output`, the script creates an output path like this:

```text
outputs/my_book_20260428_185500.jsonl
```

This keeps each run separate and makes it easier to trace a dataset back to the original PDF.

## Output Format

Each line in the output file is a JSON object with a `conversations` array:

```json
{"conversations": [{"role": "user", "content": "What is the primary function of the dataset generator?"}, {"role": "model", "content": "The dataset generator extracts text from a PDF and uses a local LLM to create question-answer pairs for instruction tuning."}]}
```

This format works well for fine-tuning pipelines such as Unsloth and Axolotl.

## Notes

- Increase `--max-tokens` if answers are getting cut off.
- Reduce `--words` or switch chunking mode if the model struggles to return valid JSON.
- The script already caps returned QA pairs to `--max-q` even if the model over-generates.
- The default `outputs/` folder is ignored by Git.
