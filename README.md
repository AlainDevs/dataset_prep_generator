# Dataset Generator

A Python script to automatically generate an instruction-tuning dataset (SFT) from a PDF file. The script extracts text from a PDF, splits it into manageable chunks, and queries a local Large Language Model (LLM) via an OpenAI-compatible API to generate Question-Answer pairs based on the text. The output is saved in a JSONL format suitable for training with tools like Unsloth.

## Prerequisites

1.  **Python Packages:** Install the required Python dependencies:
    ```bash
    pip install PyMuPDF openai
    ```
2.  **Local LLM Server:** The script is designed to connect to a local OpenAI-compatible API server. By default, it expects an MLX server running at `http://127.0.0.1:8080/v1` serving the model `froggeric/Qwen3.6-27B-Uncensored-Heretic-v2-MLX-8bit`.
    *   *Note: If you are using a different server (like vLLM, LM Studio, Ollama, or text-generation-webui) or a different model, you can modify the `base_url` and `MODEL_NAME` variables directly at the top of `generate_dataset.py`.*

## Usage

### Basic Usage

To generate a dataset using the default settings (AI semantic chunking mode, 1-5 questions per chunk), simply provide the path to your input PDF file:

```bash
python generate_dataset.py path/to/your/book.pdf
```
This will process the PDF, connect to your local LLM server, and output the generated QA pairs to a file named `book_dataset.jsonl`.

### Advanced Usage

You can customize the text chunking behavior, control the number of questions generated per chunk, and specify a custom output file name using command-line arguments:

```bash
python generate_dataset.py book.pdf --mode fixed --words 300 --output custom_dataset.jsonl --min-q 2 --max-q 4
```

## Command-Line Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `pdf_path` | **(Required)** Path to the input PDF file. | N/A |
| `--mode` | Chunking mode. Choices:<br>`page`: 1 chunk per page.<br>`fixed`: Chunks based on a fixed word count.<br>`ai`: Semantic grouping by paragraphs (up to ~600 words). | `ai` |
| `--words` | Word count per chunk when using `--mode fixed`. | `500` |
| `--output` | The name of the output JSONL file. | `book_dataset.jsonl` |
| `--min-q` | Minimum number of QA pairs to generate per valid chunk. | `1` |
| `--max-q` | Maximum number of QA pairs to generate per valid chunk. | `5` |
| `--max-retries` | Number of times to retry generating QA pairs for a chunk if the LLM output fails to parse as valid JSON. | `3` |

## Output Format

The script generates a JSONL (JSON Lines) file where each line is a valid JSON object representing a conversation. This specific conversational format is widely supported by fine-tuning frameworks like Unsloth and Axolotl.

**Example Line:**
```json
{"conversations": [{"role": "user", "content": "What is the primary function of the dataset generator?"}, {"role": "model", "content": "The dataset generator extracts text from a PDF and uses a local LLM to create Question-Answer pairs for instruction tuning."}]}
```