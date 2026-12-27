"""python examples/demo.py: checks this project's own README, split in the two most common ways."""

from pathlib import Path

import ragblind

readme = Path(__file__).parents[1] / "README.md"
text = readme.read_text(encoding="utf-8")

for size in (4000, 600):
    chunks = [text[i : i + size] for i in range(0, len(text), size - 100)]
    report = ragblind.check(readme, chunks, "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Chunks of {size} characters: {report.invisible:.0%} of the text is invisible, {report.chunks_cut} of {report.chunks} chunks are cut")
