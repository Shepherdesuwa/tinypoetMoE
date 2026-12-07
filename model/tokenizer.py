import hashlib
import json
import re
from pathlib import Path

from configs.loader import project_path
from core.files import canonical_bytes, new_directory, sha256, write_json


GENRES = ("shi", "ci", "qu")
GENRE_TO_ID = {genre: index for index, genre in enumerate(GENRES)}
GENRE_TAGS = dict(zip(GENRES, ("<SHI>", "<CI>", "<QU>")))
GENRE_NAMES = dict(zip(GENRES, ("诗", "词", "曲")))
ADDED = [*GENRE_TAGS.values(), "<TITLE>", "<TUNE>", "<BODY>", "<EOT>", "<TASK>", "<ANSWER>"]
TOKENIZER_FILES = ("vocab.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
SCHEMA = "tiny-poet-tokenizer-v1.2"


def build_tokenizer(config):
    from transformers import BertTokenizer

    output = project_path(config["output"])
    vocab = project_path(config["base_vocab"]) if config.get("base_vocab") else None
    if vocab is None or not vocab.is_file():
        from huggingface_hub import hf_hub_download

        vocab = Path(hf_hub_download(config["repository"], "vocab.txt", revision=config["revision"]))
    if sha256(vocab) != config["sha256"]:
        raise ValueError(f"Base vocabulary SHA-256 mismatch: {vocab}")
    tokenizer = BertTokenizer(str(vocab), do_lower_case=False)
    if tokenizer.add_special_tokens({"additional_special_tokens": ADDED}) != len(ADDED):
        raise ValueError("Base vocabulary already contains TinyPoet special tokens")
    samples = {}
    for text in config["rare_samples"]:
        ids = encode(tokenizer, text)
        decoded = decode_body(tokenizer, ids)
        samples[text] = {"ids": ids, "decoded": decoded, "round_trip": decoded == text}
    with new_directory(output) as temp:
        tokenizer.save_pretrained(temp)
        manifest = {
            "schema": SCHEMA,
            "repository": config["repository"],
            "revision": config["revision"],
            "base_vocab_sha256": config["sha256"],
            "license_basis": config["license_basis"],
            "files": {name: sha256(temp / name) for name in TOKENIZER_FILES},
            "vocab_size": len(tokenizer),
            "special_tokens": {name: tokenizer.convert_tokens_to_ids(name) for name in ADDED},
            "rare_samples": samples,
        }
        write_json(temp / "manifest.json", manifest)
    return manifest


def load_tokenizer(path):
    from transformers import BertTokenizer

    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA or set(manifest["files"]) != set(TOKENIZER_FILES):
        raise ValueError(f"Unsupported TinyPoet tokenizer: {path}")
    actual_hashes = {name: sha256(path / name) for name in TOKENIZER_FILES}
    if manifest["files"] != actual_hashes or manifest["base_vocab_sha256"] != actual_hashes["vocab.txt"]:
        raise ValueError(f"Tokenizer files have changed: {path}")
    tokenizer = BertTokenizer.from_pretrained(path, local_files_only=True)
    special_ids = {token: tokenizer.convert_tokens_to_ids(token) for token in ADDED}
    if (len(tokenizer) != manifest["vocab_size"] or special_ids != manifest["special_tokens"]
            or tokenizer.additional_special_tokens != ADDED
            or list(special_ids.values()) != list(range(tokenizer.vocab_size, len(tokenizer)))
            or tokenizer.do_lower_case):
        raise ValueError(f"TinyPoet tokenizer vocabulary is incompatible: {path}")
    signature = hashlib.sha256(canonical_bytes(actual_hashes)).hexdigest()
    return tokenizer, signature


def load_fast_tokenizer(path):
    from transformers import BertTokenizerFast

    original, signature = load_tokenizer(path)
    # The Rust tokenizer uses the same frozen vocabulary and normalization.
    fast = BertTokenizerFast.from_pretrained(path, local_files_only=True, from_slow=True)
    examples = ("[CLS]<SHI><BODY>床前明月光。<EOT>", "乾坤 Café 123", "󠄀𠮷 龘")
    if fast.get_vocab() != original.get_vocab() or any(
        encode(fast, sample) != encode(original, sample) for sample in examples
    ):
        raise ValueError("Fast corpus tokenizer does not match the frozen UER tokenizer")
    return fast, signature


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def decode_body(tokenizer, ids):
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    han_or_punctuation = r"\u3400-\u9fff\uf900-\ufaff，。！？；：、（）《》「」"
    return re.sub(fr"(?<=[{han_or_punctuation}]) +| +(?=[{han_or_punctuation}])", "", text)


def metadata_prompt(genre, *, title=None, tune=None, form=None):
    prefix = "[CLS]" + GENRE_TAGS[genre]
    if genre == "shi" and form:
        prefix += "体裁：" + form
    if genre != "shi" and tune:
        prefix += "<TUNE>" + tune
    if title:
        prefix += "<TITLE>" + title
    return prefix + "<BODY>"


def sft_prompt(task):
    return "[CLS]<TASK>" + task + "<ANSWER>"


def make_task(work):
    genre = work["genre"]
    if genre == "shi" and work.get("form"):
        return f"写一首{work['form']}。"
    if genre == "ci" and work.get("tune"):
        return f"按《{work['tune']}》词牌填词。"
    if genre == "qu" and work.get("tune"):
        return f"按《{work['tune']}》曲牌写曲。"
    return f"写一首{GENRE_NAMES[genre]}。"


def has_reserved_token(text, tokenizer):
    return any(token in text for token in tokenizer.all_special_tokens)
