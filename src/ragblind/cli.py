from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import Report, check
from .chunks import load_chroma, load_jsonl
from .errors import RagblindError

DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"
REASON = {"cut": "cut off", "missing": "in no chunk", "garbled": "garbled"}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragblind", description="How much of your documents can your RAG not see?")
    p.add_argument("documents", nargs="+", help="PDF, text or Markdown files, or folders with them")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--chunks", metavar="FILE", help="your chunks, as JSON or JSONL")
    where.add_argument("--chroma", metavar="FOLDER", help="your Chroma database (also needs --collection)")
    p.add_argument("--collection", help="name of the Chroma collection")
    p.add_argument("-m", "--model", default=DEFAULT, help=f"embedding model on Hugging Face, or a folder (default: {DEFAULT})")
    p.add_argument("--limit", type=int, metavar="N", help="tokens the model reads, if it doesn't say so itself")
    p.add_argument("--fail-over", type=float, metavar="PERCENT", help="exit with 1 when more than this is invisible")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--version", action="version", version=__version__)
    return p


def _percent(part: float) -> str:
    # Never show a real loss as 0%.
    if 0 < part < 0.01:
        return "under 1%"
    return "over 99%" if 0.99 < part < 1 else f"{part:.0%}"


def _pages(numbers: list[int]) -> str:
    text = ", ".join(map(str, numbers[:8]))
    return text + (f" and {len(numbers) - 8} more" if len(numbers) > 8 else "")


def _print(report: Report) -> None:
    print(f"\n{_percent(report.invisible)} of your text is invisible to search\n")
    print(f"  {_percent(report.share('cut')):>8}  cut off: {report.model} stops after {report.limit} tokens")
    print(f"  {_percent(report.share('missing')):>8}  in no chunk")
    print(f"  {_percent(report.share('garbled')):>8}  garbled inside the PDF\n")
    print(f"{report.chunks_cut} of {report.chunks} chunks are cut. The longest has {report.longest_chunk} tokens.\n")
    for d in sorted(report.documents, key=lambda d: -d.invisible):
        print(f"{d.name}: {_percent(d.invisible)} invisible")
        if d.pages_without_text:
            print(f"  No text on page {_pages(d.pages_without_text)}. Scanned pages need OCR, and are not in the percentage.")
        for lost in d.lost[:3]:
            text = lost.text if len(lost.text) <= 90 else lost.text[:87] + "..."
            print(f"  page {lost.page}, {lost.words} words {REASON[lost.reason]}: \"{text}\"")
    tips = []
    if report.chunks_cut and report.safe_characters:
        tips.append(f"Make chunks of at most about {report.safe_characters} characters, or use a model that reads more tokens.")
    if report.share("missing") > 0.02:
        tips.append("Look at how your loader and splitter handle the passages that are in no chunk.")
    if report.share("garbled"):
        tips.append("Repair garbled PDFs first, for example with https://github.com/naimatullah32/ungarble")
    if tips:
        print("\nWhat to do")
        for tip in tips:
            print(f"  - {tip}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = _parser()
    args = parser.parse_args(argv)
    if args.chroma and not args.collection:
        parser.error("--chroma needs --collection")
    try:
        chunks = load_jsonl(args.chunks) if args.chunks else load_chroma(args.chroma, args.collection)
        report = check(args.documents, chunks, args.model, limit=args.limit)
    except RagblindError as error:
        print(f"ragblind: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
    else:
        _print(report)
    return 1 if args.fail_over is not None and report.invisible * 100 > args.fail_over else 0


if __name__ == "__main__":
    sys.exit(main())
