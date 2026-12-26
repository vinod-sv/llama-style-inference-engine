"""Compare the engine with Hugging Face's local SmolLM2 tokenizer."""

from pathlib import Path
import random
import subprocess
import sys

from transformers import AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode


def compare(actual, expected, stage):
    if actual == expected:
        return
    i = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
             min(len(actual), len(expected)))
    raise AssertionError(f"{stage} at {i}: got {actual[i:i+12]!a}, expected {expected[i:i+12]!a}")


def main(engine, path):
    tokenizer = AutoTokenizer.from_pretrained(Path(path).parent, local_files_only=True, use_fast=True)

    def run(mode, data, *flags):
        return subprocess.check_output([engine, mode, path, *flags], input=data, timeout=60)

    def encode(text):
        return list(map(int, run("--encode", text.encode()).split()))

    def decode(ids, skip=False):
        flags = ["--skip-special-tokens"] if skip else []
        return run("--decode", " ".join(map(str, ids)).encode(), *flags).decode()

    rng = random.Random(42)
    samples = [
        "Hello, world!", " hello  world   ", " \n\t\r\n  \n\n   x\t \t", "\0\x1a\x7f",
        "I'M he'll we'd I'm you're won't isn't I've she'll ’s 're 'LL",
        "1234567890 foo123.45+६७८ ٣٤５ Ⅳ²¼", "café cafe\u0301\u00a0naïve\u2003a",
        "Привет! 你好，世界！日本語 العربية हिन्दी 😀 👩🏽‍💻🇮🇳",
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
        "a" * 257, " " * 129, "".join(tokenizer.get_added_vocab()),
    ]
    alphabet = "aAZz.'!? <|>_\t\n\r0123 éßñΩ字🙂\u0301\u200dत१२"
    samples.extend("".join(rng.choices(alphabet, k=rng.randrange(1, 100))) for _ in range(100))
    # Special tokens isolate cases, so only one tokenizer load is needed per CLI operation.
    text = tokenizer.eos_token.join(samples)
    expected = tokenizer.encode(text)
    compare(encode(text), expected, "encode")
    compare(encode(""), tokenizer.encode(""), "empty input")
    compare(decode(expected), text, "round trip")
    missing = "a\x04b\x06\x13\x14\x16\x1d\U00040000"
    compare(encode(missing), tokenizer.encode(missing), "missing byte symbols")
    compare(decode(expected, True), tokenizer.decode(expected, skip_special_tokens=True),
            "skip special tokens")

    # Force invalid sequences and a split emoji across individual byte tokens.
    byte_map = bytes_to_unicode()
    raw = b"\x80\xed\xa0\x80 \xf0\x9f\x98\x80 \xe2\x82"
    ids = list(range(tokenizer.vocab_size))
    ids.extend(tokenizer.convert_tokens_to_ids(byte_map[b]) for b in raw)
    compare(decode(ids), tokenizer.decode(ids), "arbitrary IDs and UTF-8 replacement")
    for mode, data in [("--encode", b"\xff"), ("--decode", b"-1"),
                       ("--decode", str(tokenizer.vocab_size).encode()), ("--decode", b"12x")]:
        result = subprocess.run([engine, mode, path], input=data, capture_output=True, timeout=60)
        if result.returncode != 1 or not result.stderr:
            raise AssertionError(f"Expected a diagnostic for {mode} {data!r}")
    print(f"{len(samples)} samples match Hugging Face, including special tokens and UTF-8 decoding.")


if __name__ == "__main__":
    main(*sys.argv[1:])
