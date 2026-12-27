<p align="center"><img src="assets/logo.svg" alt="ragblind logo" width="88"></p>
<h1 align="center">ragblind</h1>
<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_start-1a1a1a?style=for-the-badge" alt="Quick start"></a>
  <a href="#does-it-matter"><img src="https://img.shields.io/badge/Does_it_matter%3F-1a1a1a?style=for-the-badge" alt="Does it matter?"></a>
  <a href="#fix-it"><img src="https://img.shields.io/badge/Fix_it-1a1a1a?style=for-the-badge" alt="Fix it"></a>
  <a href="#limits"><img src="https://img.shields.io/badge/Limits-1a1a1a?style=for-the-badge" alt="Limits"></a>
</p>
<p align="center">
  <strong>How much of your documents can your RAG not see?</strong><br>
  Finds text that was cut off by the embedding model, lost while chunking, or garbled in the PDF.
</p>
<p align="center">
  <a href="https://github.com/naimatullah32/ragblind/actions/workflows/test.yml"><img src="https://github.com/naimatullah32/ragblind/actions/workflows/test.yml/badge.svg" alt="test status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10 or newer">
</p>

---

Your RAG says "the document doesn't mention that", but it does. Often the model never read that part.

Embedding models read a fixed number of tokens. `all-MiniLM-L6-v2` reads 256. If a chunk is longer, the rest is dropped, without an error and usually without a warning. The chunk is in your database, complete, and looks fine.

<p align="center"><img src="assets/demo.svg" width="680" alt="ragblind reports that 64% of the text is invisible, and why"></p>

## Quick start

You need Python 3.10 or newer.

```bash
pip install git+https://github.com/naimatullah32/ragblind
```

**In your own code**, right before you create embeddings:

```python
import ragblind

report = ragblind.check("docs/", chunks, "sentence-transformers/all-MiniLM-L6-v2")
print(f"{report.invisible:.0%} of the text is invisible")
```

`docs/` holds your original PDF, text or Markdown files. `chunks` is the list you are about to embed: strings, dicts, LangChain `Document`s or LlamaIndex nodes. Instead of a name you can pass your loaded `SentenceTransformer`.

**On an existing Chroma database:**

```bash
pip install "ragblind[chroma] @ git+https://github.com/naimatullah32/ragblind"
ragblind docs/ --chroma ./chroma_db --collection my_docs --model BAAI/bge-small-en-v1.5
```

**From any other database**, export the chunk texts as JSON or JSONL (`{"text": "..."}` on each line):

```bash
ragblind docs/ --chunks chunks.jsonl --model BAAI/bge-small-en-v1.5
```

Use the same model as in your RAG. Only its small tokenizer file is downloaded, not the model. Your documents stay on your computer.

**See it work now:** clone this repository, then run `pip install .` and `python examples/demo.py`.

## Does it matter?

We put two papers and a long README into a small RAG with the real `all-MiniLM-L6-v2` model. Then we searched for 400 sentences taken from the documents, and checked if a chunk with that sentence was in the top 3.

| Chunk size | Invisible text | Found, if the model read the sentence | Found, if it was cut off |
| --- | --- | --- | --- |
| 4000 characters, the LangChain default | 64% | 90% of 108 | **37% of 291** |
| 2000 characters | 34% | 85% of 233 | **33% of 165** |
| 1000 characters | 3% | 79% of 390 | 57% of 7 |
| 700 characters | 2% | 82% of 373 | none cut off |

Cut sentences are sometimes found anyway, because the start of the chunk is about the same topic. The remaining 2% are words in tables and figures that the PDF reader of the RAG put in another order.

This is one small test with three documents. If your chunks are already small, you will probably see a low number, and that is good news.

## Fix it

1. **Make chunks smaller.** ragblind suggests a size that fits your text and model. Better still, let your splitter count with the tokenizer of the model:

   ```python
   from langchain_text_splitters import RecursiveCharacterTextSplitter
   from transformers import AutoTokenizer

   tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
   splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tokenizer, chunk_size=250, chunk_overlap=30)
   ```

2. **Or use a model that reads more.**
3. **Repair garbled PDFs** before you load them, for example with [ungarble](https://github.com/naimatullah32/ungarble).
4. **Create the embeddings again.** Existing ones don't change by themselves.

To keep it fixed, add `--fail-over 5` in CI. The command then ends with `1` when more than 5% is invisible.

## What the words mean

| Reason | Meaning |
| --- | --- |
| cut off | It is in a chunk, but after the point where the model stops reading |
| in no chunk | Your loader or splitter dropped it, or changed the words |
| garbled | The PDF itself stores nonsense, so nothing can find it |
| No text on page | A scanned page. It needs OCR, and is not part of the percentage |

## Limits

- **"Invisible" is about vector search.** Keyword search, also as part of hybrid search, can still find the text.
- It compares words, five in a row. If your pipeline rewrites or summarizes the text, that shows up as "in no chunk", even when nothing important is lost.
- Text that occurs twice counts as visible when one copy is visible.
- It notices only obviously garbled pages. To check a PDF thoroughly, use `ungarble FILE.pdf --check`.
- The model must have a `tokenizer.json` on Hugging Face. OpenAI and other hosted models are not supported. Some of them refuse long texts with an error instead of cutting them.
- It doesn't check rerankers, and doesn't say if your answers are good.
- PDF, text and Markdown only.

## Command reference

| Option | What it does |
| --- | --- |
| `--chunks FILE` | Your chunks as JSON or JSONL |
| `--chroma FOLDER --collection NAME` | Reads the chunks from a Chroma database |
| `--model NAME` | Embedding model on Hugging Face, or a folder |
| `--limit N` | Tokens the model reads, if your setup differs or the model doesn't say |
| `--fail-over PERCENT` | Exit code `1` when more than this is invisible |
| `--json` | Prints the result as JSON |

Exit code `2` means that the check could not run.

## Contributing

If the number looks wrong for your documents, please [open an issue](https://github.com/naimatullah32/ragblind/issues) with a small example that has no private data. To run the tests: `pip install -e ".[test]"`, then `pytest`.

MIT © [Niamat Ullah](https://github.com/naimatullah32)
