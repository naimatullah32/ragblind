import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors


@pytest.fixture(scope="session")
def model(tmp_path_factory):
    """One token per word, two special tokens, reads 12 tokens. Easy to count by hand."""
    folder = tmp_path_factory.mktemp("model")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 12}))
    return str(folder)


def words(start, stop):
    return " ".join(f"word{i}" for i in range(start, stop))
