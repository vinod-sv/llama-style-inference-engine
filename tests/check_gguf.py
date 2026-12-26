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


GGML_TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q5_0": 6, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14}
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
        directory += struct.pack("<IQ", GGML_TYPES[dtype], len(data))
        data += raw
    return directory + bytes(-len(directory) % 32) + data


def q4_k_block(rng):
    # Eight 32-weight groups, each with its own unsigned six-bit scale and minimum.
    d, dmin = 1 / 8192, 1 / 1024
    scales = [rng.randrange(64) for _ in range(8)]
    mins = [rng.randrange(64) for _ in range(8)]
    q = [rng.randrange(16) for _ in range(256)]
    reference = [d * scales[i // 32] * value - dmin * mins[i // 32] for i, value in enumerate(q)]
    packed = bytearray(struct.pack("<ee", d, dmin))
    # The last four groups borrow the two high bits in the first eight bytes.
    for fields in (scales, mins):
        packed += bytes(fields[i] | ((fields[i+4] >> 4) << 6) for i in range(4))
    packed += bytes((scales[i] & 15) | ((mins[i] & 15) << 4) for i in range(4, 8))
    packed += bytes(q[i+j] | (q[i+j+32] << 4) for i in range(0, 256, 64) for j in range(32))
    return packed, reference


def q6_k_block(rng):
    d = 1 / 32768
    scales = [rng.randint(-128, 127) for _ in range(16)]
    q = [rng.randint(-32, 31) for _ in range(256)]
    reference = [d * scales[i // 16] * value for i, value in enumerate(q)]
    # Within each 128-weight half, four lanes share their high bits in one byte.
    low, high = bytearray(128), bytearray(64)
    for i, value in enumerate(q):
        half, j = divmod(i, 128)
        unsigned = value + 32
        low[64 * half + j % 64] |= (unsigned & 15) << (4 * (j // 64))
        high[32 * half + j % 32] |= (unsigned >> 4) << (2 * (j // 32))
    return low + high + struct.pack("<16be", *scales, d), reference


def quantized_blocks(rng, count, dtype):
    # Choose exactly representable FP16 scales, varying even within a single row.
    packed, expanded = bytearray(), bytearray()
    scales = (1 / 1024, -1 / 2048, 0.0, 3 / 2048, -1 / 1024)
    size = 256 if dtype.endswith("_K") else 32
    assert count % size == 0
    for block in range(count // size):
        if dtype in ("Q4_K", "Q6_K"):
            raw, reference = q4_k_block(rng) if dtype == "Q4_K" else q6_k_block(rng)
            packed += raw
            expanded += struct.pack("<256f", *reference)
            continue
        scale = scales[block % len(scales)]
        if dtype in ("Q4_0", "Q5_0"):
            bias = 8 if dtype == "Q4_0" else 16
            scale *= 128 // bias
            values = [rng.randrange(-bias, bias) for _ in range(32)]
            codes = [value + bias for value in values]
            packed += struct.pack("<e", scale)
            if dtype == "Q5_0":
                packed += struct.pack("<I", sum((q >> 4) << i for i, q in enumerate(codes)))
            packed += bytes((lo & 15) | ((hi & 15) << 4) for lo, hi in zip(codes[:16], codes[16:]))
        else:
            values = [rng.randint(-128, 127) for _ in range(32)]
            packed += struct.pack("<e32b", scale, *values)
        expanded += struct.pack("<32f", *(scale * q for q in values))
    return packed, expanded


def fixture(precision, tied, width=24, intermediate=32):
    rng = random.Random(19)
    header, data, tensors = {}, bytearray(), {}

    def add(hf, gg, *shape):
        dtype = precision if len(shape) == 2 else "F32"
        if dtype.startswith("Q") and gg == "blk.0.attn_output":
            dtype = "F32"  # Exercise mixed matrix types within one attention block.
        if dtype.startswith("Q"):
            raw, reference = quantized_blocks(rng, math.prod(shape), dtype)
        else:
            code = "<e" if dtype == "F16" else "<f"
            values = [rng.uniform(-0.25, 0.25) + (len(shape) == 1) for _ in range(math.prod(shape))]
            raw = reference = b"".join(struct.pack(code, x) for x in values)
        header[hf + ".weight"] = dict(dtype="F32" if dtype.startswith("Q") else dtype, shape=shape,
                                     data_offsets=[len(data), len(data) + len(reference)])
        data.extend(reference)
        if gg in ("blk.0.attn_q", "blk.0.attn_k"):
            # Interleave the two halves of each head, keeping whole packed rows intact.
            stride = len(raw) // shape[0]
            rows = [raw[i:i+stride] for i in range(0, len(raw), stride)]
            head = width // CONFIG["num_attention_heads"]
            raw = b"".join(rows[h+i+j] for h in range(0, shape[0], head)
                           for i in range(head // 2) for j in (0, head // 2))
        tensors[gg + ".weight"] = (shape, dtype, raw)

    add("model.embed_tokens", "token_embd", 5, width)
    add("model.norm", "output_norm", width)
    if not tied:
        add("lm_head", "output", 5, width)
    layer = "model.layers.0."
    add(layer + "input_layernorm", "blk.0.attn_norm", width)
    add(layer + "post_attention_layernorm", "blk.0.ffn_norm", width)
    for name, rows in (("q", width), ("k", width // 2), ("v", width // 2), ("o", width)):
        suffix = "output" if name == "o" else name
        add(layer + f"self_attn.{name}_proj", "blk.0.attn_" + suffix, rows, width)
    for name in ("gate", "up", "down"):
        shape = (width, intermediate) if name == "down" else (intermediate, width)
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

    for precision in ("Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q6_K", "F32", "F16"):
        width, intermediate = (64, 32) if precision.startswith("Q") else (24, 32)
        if precision.endswith("_K"):
            width = intermediate = 256
        metadata = {**METADATA, "llama.embedding_length": width,
                    "llama.feed_forward_length": intermediate,
                    "llama.rope.dimension_count": width // CONFIG["num_attention_heads"]}
        for tied in (True, False):
            blob, tensors = fixture(precision, tied, width, intermediate)
            config.write_text(json.dumps(dict(CONFIG, hidden_size=width, intermediate_size=intermediate,
                                              tie_word_embeddings=tied)))
            weights.write_bytes(blob)
            model.write_bytes(gguf(metadata, tensors))
            expected = run("--checkpoint-logits", config, weights)
            modes = ["--gguf-logits"]
            if precision.startswith("Q"):
                modes.append("--gguf-logits-expanded")
            for mode in modes:
                actual = run(mode, model)
                if len(actual) != len(expected) or len(actual) != 5 or not all(
                        math.isclose(x, y, abs_tol=1e-6) for x, y in zip(actual, expected)):
                    raise AssertionError((precision, tied, mode, actual, expected))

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
    print("GGUF F32/F16 and packed/expanded Q4_0/Q5_0/Q8_0/Q4_K/Q6_K GQA logits match SafeTensors "
          "with tied and untied heads. Invalid models rejected.")
    if len(sys.argv) == 4:
        check_smollm2(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
