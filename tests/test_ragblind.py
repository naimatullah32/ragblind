import json
import os
from types import SimpleNamespace

import pytest
from conftest import words

import ragblind
from ragblind import cli
from ragblind.documents import looks_garbled


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text(words(0, 40), encoding="utf-8")
    return path


def test_counts_exactly_what_is_cut_and_missing(doc, model):
    # The model reads 12 tokens, 2 of them special: 10 words of each chunk.
    report = ragblind.check(doc, [words(0, 15), words(15, 25)], model)
    d = report.documents[0]
    assert (d.words, d.seen, d.cut, d.missing, d.garbled) == (40, 20, 5, 15, 0)
    assert report.invisible == 0.5
    assert (report.chunks, report.chunks_cut, report.longest_chunk) == (2, 1, 17)
    assert [(x.reason, x.words) for x in d.lost] == [("missing", 15), ("cut", 5)]
    assert d.lost[0].text == words(25, 40)


def test_overlap_that_covers_the_cut_part_is_not_lost(doc, model):
    chunks = [words(0, 15), words(10, 20), words(20, 30), words(30, 40)]
    assert ragblind.check(doc, chunks, model).invisible == 0


def test_a_chunk_of_exactly_the_limit_is_not_cut(doc, model):
    assert ragblind.check(doc, [words(0, 10)], model).chunks_cut == 0
    assert ragblind.check(doc, [words(0, 11)], model).chunks_cut == 1


def test_spaces_capitals_and_short_chunks_make_no_difference(tmp_path, model):
    path = tmp_path / "a.md"
    path.write_text("# Refund policy\n\nWe refund within   14 days.\nThanks")
    report = ragblind.check(path, ["refund POLICY", "we refund\nwithin 14 days", "Thanks"], model)
    assert report.invisible == 0


def test_chinese_and_urdu_text(tmp_path, model):
    for text in ("我们会在十四天内退款请保留收据", "ہم چودہ دن کے اندر رقم واپس کرتے ہیں"):
        path = tmp_path / "a.txt"
        path.write_text(text, encoding="utf-8")
        assert ragblind.check(path, [text], model).invisible == 0
        assert ragblind.check(path, ["something else"], model).invisible == 1


def test_accepts_what_rag_libraries_use(doc, model):
    from langchain_core.documents import Document

    text = words(0, 10)
    node = SimpleNamespace(text=text)
    for chunk in (text, {"text": text}, {"page_content": text}, Document(page_content=text), node):
        assert ragblind.check(doc, [chunk], model).documents[0].seen == 10
    with pytest.raises(ragblind.RagblindError, match="none of these fields"):
        ragblind.check(doc, [{"id": 1}], model)


def test_loaded_model_is_used_and_not_changed(doc, model):
    tokenizer = ragblind.Model.load(model)._tokenizer
    tokenizer.enable_truncation(5)
    loaded = SimpleNamespace(tokenizer=SimpleNamespace(backend_tokenizer=tokenizer), max_seq_length=7)
    report = ragblind.check(doc, [words(0, 40)], loaded)
    assert (report.limit, report.documents[0].seen) == (7, 5)
    assert tokenizer.truncation["max_length"] == 5


def test_garbled_text_is_noticed_but_normal_text_is_not():
    assert looks_garbled("7KHTXLFNEURZQIR[MXPSVRYHUWKHOD]" * 12)
    assert looks_garbled("\x04\x05\x06\x07\x08" * 30)
    assert not looks_garbled("The quick brown fox jumps over the lazy dog. " * 12)
    assert not looks_garbled("ہم چودہ دن کے اندر رقم واپس کرتے ہیں " * 12)
    assert not looks_garbled("for (int i = 0; i < n; i++) { ptr->next = strncpy(dst, src, sz); } " * 12)
    assert not looks_garbled("PLEASE READ THESE TERMS BEFORE YOU SIGN. " * 12)
    assert not looks_garbled("1,200 3.45 99% | 12 " * 40)


def test_garbled_pages_count_as_invisible(monkeypatch, tmp_path, model):
    from ragblind import documents

    pages = [documents.Page(1, words(0, 10)), documents.Page(2, "\x04\x05\x06\x07\x08 " * 30, "garbled"), documents.Page(3, "", "no text")]
    monkeypatch.setattr(documents, "read", lambda _: [documents.Document("a.pdf", pages)])
    d = ragblind.check("a.pdf", [words(0, 10)], model).documents[0]
    assert (d.words, d.seen, d.garbled, d.pages_without_text) == (40, 10, 30, [3])


def test_chroma(doc, model, tmp_path):
    chromadb = pytest.importorskip("chromadb")
    folder = str(tmp_path / "db")
    client = chromadb.PersistentClient(folder, settings=chromadb.Settings(anonymized_telemetry=False))
    client.create_collection("docs").add(ids=["a", "b"], documents=[words(0, 15), words(15, 25)], embeddings=[[0.1], [0.2]])
    assert sorted(ragblind.load_chroma(folder, "docs")) == sorted([words(0, 15), words(15, 25)])
    with pytest.raises(ragblind.RagblindError, match="There are: docs"):
        ragblind.load_chroma(folder, "nope")
    with pytest.raises(ragblind.RagblindError, match="No Chroma database"):
        ragblind.load_chroma(tmp_path / "other", "docs")
    assert not os.path.exists(tmp_path / "other")


def test_command_line(doc, model, tmp_path, capsys):
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("\n".join(json.dumps({"text": t}) for t in (words(0, 15), words(15, 25))))
    args = [str(doc), "--chunks", str(chunks), "--model", model]
    assert cli.main(args) == 0
    assert "50% of your text is invisible" in capsys.readouterr().out
    assert cli.main([*args, "--fail-over", "10"]) == 1
    assert cli.main([*args, "--fail-over", "50"]) == 0
    capsys.readouterr()
    assert cli.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["invisible"] == 0.5
    assert cli.main([str(tmp_path / "nothing"), "--chunks", str(chunks), "--model", model]) == 2
    chunks.write_text("not json")
    assert cli.main(args) == 2


@pytest.mark.skipif(not os.environ.get("RAGBLIND_ONLINE"), reason="set RAGBLIND_ONLINE=1 to download from Hugging Face")
def test_real_models_from_hugging_face():
    assert ragblind.Model.load("sentence-transformers/all-MiniLM-L6-v2").limit == 256
    assert ragblind.Model.load("BAAI/bge-small-en-v1.5").limit == 512
    with pytest.raises(ragblind.RagblindError, match="Could not find"):
        ragblind.Model.load("nobody/there-is-no-such-model")


@pytest.mark.skipif(not os.environ.get("RAGBLIND_ONLINE"), reason="set RAGBLIND_ONLINE=1 to download from Hugging Face")
def test_the_real_model_ignores_exactly_the_text_we_call_cut():
    st = pytest.importorskip("sentence_transformers")
    encoder = st.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    text = "Refunds are paid within fourteen days. " * 60
    end, _ = ragblind.Model.of(encoder).visible(text)
    whole = encoder.encode(text)
    assert abs(whole - encoder.encode(text[:end] + " Completely different words about volcanoes.")).max() < 1e-5
    assert abs(whole - encoder.encode(text[: end - 40])).max() > 1e-3
