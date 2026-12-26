"""Compare GGUF with SafeTensors on tiny fixtures and optionally a local SmolLM2 pair."""

import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

from check_safetensors import encode


CONFIG = dict(model_type="llama", hidden_act="silu", vocab_size=5, hidden_size=24,
              intermediate_size=32, num_hidden_layers=1, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=16, rms_norm_eps=1e-5,
              rope_theta=500000.0)
METADATA = {
    "general.architecture": "llama",
    "llama.vocab_size": 5,
    "llama.embedding_length": 24,
    "llama.feed_forward_length": 32,
    "llama.block_count": 1,
    "llama.context_length": 16,
    "llama.attention.head_count": 4,
    "llama.attention.head_count_kv": 2,
    "llama.attention.layer_norm_rms_epsilon": 1e-5,
    "llama.rope.dimension_count": 6,
    "llama.rope.freq_base": 500000.0,
}


def string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf(metadata, tensors):
    directory = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        directory += string(key)
        if isinstance(value, str):
            directory += struct.pack("<I", 8) + string(value)
        elif isinstance(value, float):
            directory += struct.pack("<If", 6, value)
        else:
            directory += struct.pack("<II", 4, value)
    data = bytearray()
    for name, (shape, dtype, raw) in tensors.items():
        data += bytes(-len(data) % 32)
        directory += string(name) + struct.pack("<I", len(shape))
        # GGML lists the contiguous dimension first. Matrix bytes remain row-major.
        directory += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        directory += struct.pack("<IQ", {"F32": 0, "F16": 1}[dtype], len(data))
        data += raw
    return directory + bytes(-len(directory) % 32) + data


def fixture(precision, tied):
    rng = random.Random(19)
    header, data, tensors = {}, bytearray(), {}

    def add(hf, gg, *shape):
        dtype = precision if len(shape) == 2 else "F32"
        code = "<e" if dtype == "F16" else "<f"
        values = [rng.uniform(-0.25, 0.25) + (len(shape) == 1) for _ in range(math.prod(shape))]
        raw = b"".join(struct.pack(code, x) for x in values)
        header[hf + ".weight"] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
        if gg in ("blk.0.attn_q", "blk.0.attn_k"):
            # Each six-row head changes from [x0,x1,x2,y0,y1,y2] to adjacent pairs.
            # Six makes this permutation different from its inverse.
            stride = shape[1] * struct.calcsize(code)
            rows = [raw[i:i+stride] for i in range(0, len(raw), stride)]
            raw = b"".join(rows[h+i] for h in range(0, shape[0], 6) for i in (0, 3, 1, 4, 2, 5))
        tensors[gg + ".weight"] = (shape, dtype, raw)

    add("model.embed_tokens", "token_embd", 5, 24)
    add("model.norm", "output_norm", 24)
    if not tied:
        add("lm_head", "output", 5, 24)
    layer = "model.layers.0."
    add(layer + "input_layernorm", "blk.0.attn_norm", 24)
    add(layer + "post_attention_layernorm", "blk.0.ffn_norm", 24)
    for name, rows in (("q", 24), ("k", 12), ("v", 12), ("o", 24)):
        suffix = "output" if name == "o" else name
        add(layer + f"self_attn.{name}_proj", "blk.0.attn_" + suffix, rows, 24)
    for name in ("gate", "up", "down"):
        shape = (24, 32) if name == "down" else (32, 24)
        add(layer + f"mlp.{name}_proj", "blk.0.ffn_" + name, *shape)
    return encode(header, data), tensors


def check(directory, engine):
    config, weights, model = (directory / name for name in ("config.json", "model.safetensors", "tiny.gguf"))
    ids = ["4", "1", "2", "0", "3"]

    def run(*args, invalid=None):
        result = subprocess.run([engine, *args, *ids], capture_output=True, text=True, timeout=10)
        if invalid:
            if result.returncode != 1 or not result.stderr.strip():
                raise AssertionError(f"{invalid}: expected a diagnostic, got {result}")
            return
        if result.returncode:
            raise AssertionError(result.stderr)
        return list(map(float, result.stdout.split()))

    for precision in ("F32", "F16"):
        for tied in (True, False):
            blob, tensors = fixture(precision, tied)
            config.write_text(json.dumps(dict(CONFIG, tie_word_embeddings=tied)))
            weights.write_bytes(blob)
            model.write_bytes(gguf(METADATA, tensors))
            expected = run("--checkpoint-logits", config, weights)
            actual = run("--gguf-logits", model)
            if len(actual) != len(expected) or len(actual) != 5 or not all(
                    math.isclose(x, y, abs_tol=1e-6) for x, y in zip(actual, expected)):
                raise AssertionError((precision, tied, actual, expected))

    def reject(blob, reason):
        model.write_bytes(blob)
        run("--gguf-logits", model, invalid=reason)

    reject(gguf(METADATA, tensors)[:-1], "truncated data")
    for key, value in (("general.architecture", "other"), ("llama.rope.dimension_count", 4),
                       ("llama.attention.head_count_kv", 3), ("llama.block_count", "1")):
        reject(gguf({**METADATA, key: value}, tensors), key)
    shape, dtype, raw = tensors.pop("blk.0.attn_k.weight")
    reject(gguf(METADATA, tensors), "missing K")
    tensors["blk.0.attn_k.weight"] = (shape[::-1], dtype, raw)
    reject(gguf(METADATA, tensors), "transposed K")


def check_smollm2(engine, gguf_path, directory):
    prompt = "The capital of France is"
    ids = subprocess.check_output([engine, "--encode", directory / "tokenizer.json"],
                                  input=prompt.encode()).decode().split()

    def logits(*args):
        output = subprocess.check_output([engine, *args, *ids], text=True)
        values = list(map(float, output.split()))
        if len(values) != 49152 or not all(map(math.isfinite, values)):
            raise AssertionError("Expected 49,152 finite SmolLM2 logits")
        return values

    ref = logits("--checkpoint-logits", directory / "config.json", directory / "model.safetensors")
    actual = logits("--gguf-logits", gguf_path)
    error = max(abs(x - y) for x, y in zip(ref, actual))
    if error > 1e-3 or ref.index(max(ref)) != actual.index(max(actual)):
        raise AssertionError(f"SmolLM2 logits differ, max absolute error {error}")
    for mode in ("--complete", "--chat"):
        cmd = [engine, "--model-dir", directory, mode, prompt, "--max-new-tokens", "4", "--show-ids"]
        expected = subprocess.run(cmd, capture_output=True, check=True)
        result = subprocess.run([*cmd, "--gguf", gguf_path], capture_output=True, check=True)
        if (result.stdout, result.stderr) != (expected.stdout, expected.stderr):
            raise AssertionError(f"{mode} generated different text or token IDs")
    print(f"SmolLM2 max absolute error {error:.6g}, next ID {actual.index(max(actual))}. "
          "Completion and chat agree.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4):
        sys.exit("Usage: check_gguf.py ENGINE [GGUF_FILE HF_DIRECTORY]")
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), sys.argv[1])
    print("GGUF F32/F16 GQA logits match SafeTensors with tied and untied heads. Invalid models rejected.")
    if len(sys.argv) == 4:
        check_smollm2(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
