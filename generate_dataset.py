import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import fitz  # PyMuPDF
from openai import OpenAI

# --- Configuration ---
# Point the OpenAI client to your local MLX server
client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="not-needed" # MLX server doesn't require an API key
)

MODEL_NAME = "froggeric/Qwen3.6-27B-Uncensored-Heretic-v2-MLX-8bit"


def build_output_path(pdf_path, output_dir, output_path=None):
    """Builds a timestamped output path from the PDF name unless overridden."""
    if output_path:
        final_path = Path(output_path)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        return final_path

    pdf_stem = Path(pdf_path).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", pdf_stem).strip("._") or "dataset"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory / f"{safe_stem}_{timestamp}.jsonl"

def extract_text_from_pdf(pdf_path):
    """Reads a PDF and returns a list of strings, one per page."""
    print(f"Reading PDF: {pdf_path}...")
    doc = fitz.open(pdf_path)
    pages = [page.get_text("text") for page in doc]
    return pages

def get_chunks(pages, mode, chunk_size=500):
    """Splits the text into chunks based on the selected mode."""
    chunks = []
    
    if mode == "page":
        chunks = [page.strip() for page in pages if page.strip()]
        
    elif mode == "fixed":
        full_text = " ".join(pages)
        words = full_text.split()
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i:i + chunk_size]))
            
    elif mode == "ai":
        # Semantic grouping: Split by paragraphs, group up to ~600 words
        full_text = "\n".join(pages)
        paragraphs = re.split(r'\n\s*\n', full_text)
        
        current_chunk = ""
        for para in paragraphs:
            para = para.strip()
            if not para: continue
            
            if len((current_chunk + " " + para).split()) < 600:
                current_chunk += "\n\n" + para
            else:
                chunks.append(current_chunk.strip())
                current_chunk = para
        if current_chunk:
            chunks.append(current_chunk.strip())
            
    return chunks

def generate_qa_pairs(chunk, min_q, max_q, max_retries, max_tokens):
    """Sends a chunk to the local Qwen MLX server using the OpenAI library, with retries."""
    
    # Notice the {{ and }} for the JSON example to prevent f-string formatting errors
    system_prompt = f"""You are Qwen, created by Alibaba Cloud. You are a helpful assistant. <|think_off|>
You are an expert data curator creating a dataset to train an AI. Read the provided text excerpt. 
1. If the text is useless (e.g., table of contents, copyright page, references, blank), return an empty array: []
2. If the text contains useful narrative, facts, or lore, generate between {min_q} and {max_q} Question-Answer pairs based ONLY on this text.

CRITICAL RULES FOR QUESTIONS:
- The questions MUST be self-contained. 
- NEVER use phrases like "According to the text", "In the abstract", "As mentioned in the chapter", or "Based on the excerpt".
- Frame the questions as if asking a domain expert. 
- Vary the question types (e.g., Ask for definitions, summaries, implications, or lists).

CRITICAL INSTRUCTION: You must output ONLY a valid JSON array of objects. No markdown formatting, no introductory text.
FORMAT EXACTLY LIKE THIS: [{{"question": "...", "answer": "..."}}]"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Text excerpt:\n\n{chunk}"}
                ],
                temperature=0.7,
                top_p=0.8,
                max_tokens=max_tokens
            )
            
            output = response.choices[0].message.content.strip()
            
            # Robust JSON extraction: Find everything between the first [ and the last ]
            json_match = re.search(r'\[.*\]', output, re.DOTALL)
            if json_match:
                clean_json_str = json_match.group(0)
                qa_pairs = json.loads(clean_json_str)
                
                if isinstance(qa_pairs, list):
                    return qa_pairs[:max_q] # Cap at max_q just in case the AI over-generates
            
            # If we didn't return above, the JSON was missing or malformed.
            raise ValueError("No valid JSON array found in output.")
            
        except Exception as e:
            if attempt < max_retries - 1:
                # Silently retry if we haven't hit the max yet
                continue
            else:
                # If we fail on the final attempt, print the error and return an empty list
                print(f"\n  [!] Failed after {max_retries} attempts. Error: {e}")
                return []

def main():
    parser = argparse.ArgumentParser(description="Generate an Unsloth SFT dataset from a PDF.")
    parser.add_argument("pdf_path", help="Path to the input PDF file")
    parser.add_argument("--mode", choices=["page", "fixed", "ai"], default="ai", 
                        help="Chunking mode: 'page', 'fixed', or 'ai' (semantic paragraphs)")
    parser.add_argument("--words", type=int, default=500, help="Word count for 'fixed' mode")
    parser.add_argument("--output", help="Explicit output JSONL file path (overrides auto naming)")
    parser.add_argument("--output-dir", default="outputs", help="Folder for auto-named output files")
    parser.add_argument("--min-q", type=int, default=1, help="Minimum questions per valid chunk")
    parser.add_argument("--max-q", type=int, default=5, help="Maximum questions per valid chunk")
    parser.add_argument("--max-tokens", type=int, default=1500, help="Maximum completion tokens per chunk")
    parser.add_argument("--max-retries", type=int, default=3, help="How many times to retry a chunk if JSON parsing fails")
    
    args = parser.parse_args()
    output_path = build_output_path(args.pdf_path, args.output_dir, args.output)

    pages = extract_text_from_pdf(args.pdf_path)
    chunks = get_chunks(pages, mode=args.mode, chunk_size=args.words)
    
    print(f"PDF split into {len(chunks)} chunks using '{args.mode}' mode.")
    print(f"Settings: {args.min_q}-{args.max_q} questions/chunk, {args.max_retries} max retries.")
    print(f"Completion token limit: {args.max_tokens}")
    print(f"Output file: {output_path}")
    print(f"Connecting to local server via OpenAI client...\n")

    total_pairs = 0

    with open(output_path, "w", encoding="utf-8") as outfile:
        for i, chunk in enumerate(chunks):
            # Print progress on the same line. Clear line padding to prevent text overlap.
            print(f"Processing chunk {i+1}/{len(chunks)} | Total QA pairs generated: {total_pairs}".ljust(80), end="\r")
            
            qa_pairs = generate_qa_pairs(chunk, args.min_q, args.max_q, args.max_retries, args.max_tokens)
            
            for pair in qa_pairs:
                if "question" in pair and "answer" in pair:
                    jsonl_line = {
                        "conversations": [
                            {"role": "user", "content": pair["question"]},
                            {"role": "model", "content": pair["answer"]}
                        ]
                    }
                    outfile.write(json.dumps(jsonl_line) + "\n")
                    total_pairs += 1

    print(f"\n\nDone! Successfully generated {total_pairs} QA pairs.")
    print(f"Dataset saved to {output_path}")

if __name__ == "__main__":
    main()
