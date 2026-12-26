"""Exercise checkpoint loading with tiny, independently encoded SafeTensors files."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


CONFIG = dict(model_type="llama", hidden_act="silu", vocab_size=3, hidden_size=4,
              intermediate_size=6, num_hidden_layers=1, num_attention_heads=2,
              num_key_value_heads=1, max_position_embeddings=16, rms_norm_eps=1e-5)
EMBED = "model.embed_tokens.weight"
TABLE = [1, 0, 0, 0, 0, -1, 0, 0, -0.5, 1, 2, -0.25]


def fixture(dtype="F32", head=None):
    header = {"__metadata__": {"format": "pt"}}
    data = bytearray()

    def add(name, shape, values):
        start = len(data)
        for value in values:
            # All fixture values are exactly representable in each format.
            if dtype == "BF16":
                data.extend(struct.pack("<f", value)[2:])
            else:
                data.extend(struct.pack("<e" if dtype == "F16" else "<f", value))
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    add(EMBED, [3, 4], TABLE)
    add("model.norm.weight", [4], [1] * 4)
    if head is not None:
        add("lm_head.weight", [3, 4], head)
    layer = "model.layers.0."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        add(layer + norm + ".weight", [4], [1] * 4)
    for name in ("q", "k", "v", "o", "up", "gate", "down"):
        block = "self_attn" if name in ("q", "k", "v", "o") else "mlp"
        shape = {"q": [4, 4], "o": [4, 4], "k": [2, 4], "v": [2, 4],
                 "gate": [6, 4], "up": [6, 4], "down": [4, 6]}[name]
        add(f"{layer}{block}.{name}_proj.weight", shape, [0] * math.prod(shape))
    return header, data


def encode(header, data):
    raw = json.dumps(header, sort_keys=True).encode() if isinstance(header, dict) else header
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def check(directory, engine):
    config = directory / "config.json"
    weights = directory / "model.safetensors"

    def run(blob, tied=True, invalid=None):
        config.write_text(json.dumps(dict(CONFIG, tie_word_embeddings=tied)))
        weights.write_bytes(blob)
        result = subprocess.run([engine, "--checkpoint-logits", config, weights, "1", "2"],
                                capture_output=True, text=True, timeout=10)
        if invalid:
            if result.returncode != 1 or not result.stderr.strip():
                raise AssertionError(f"{invalid}: expected a diagnostic, got {result}")
            return
        if result.returncode:
            raise AssertionError(result.stderr)
        # Zero projections leave the last embedding unchanged until the final RMSNorm.
        row = TABLE[-4:]
        rms = math.sqrt(sum(x * x for x in row) / 4 + CONFIG["rms_norm_eps"])
        head = TABLE if tied else TABLE[::-1]
        expected = [sum(x * y for x, y in zip(row, head[i:i+4])) / rms for i in (0, 4, 8)]
        actual = list(map(float, result.stdout.split()))
        if len(actual) != 3 or not all(math.isclose(x, y, abs_tol=1e-5)
                                       for x, y in zip(actual, expected)):
            raise AssertionError((actual, expected))

    for dtype in ("F32", "F16", "BF16"):
        run(encode(*fixture(dtype)))
    run(encode(*fixture(head=TABLE)))
    independent = encode(*fixture(head=TABLE[::-1]))
    run(independent, tied=False)
    run(independent, invalid="conflicting tied head")
    header, data = fixture()
    blob = encode(header, data)
    run(blob, tied=False, invalid="missing untied head")
    run(blob[:5], invalid="short length")
    run(struct.pack("<Q", 2**64 - 1), invalid="oversized header")
    run(blob[:-1], invalid="truncated tensor")
    run(blob + b"x", invalid="unclaimed data")
    run(encode(b"{", data), invalid="bad JSON")
    duplicate = b'{"__metadata__":{},' + json.dumps(header).encode()[1:]
    run(encode(duplicate, data), invalid="duplicate header key")
    for name, change in [
        ("transposed shape", dict(shape=[4, 3])),
        ("overflow", dict(shape=[2**63, 2])),
        ("unsupported dtype", dict(dtype="I32")),
        ("negative offset", dict(data_offsets=[-1, 47])),
        ("reversed offsets", dict(data_offsets=[48, 0])),
        ("overlap", dict(data_offsets=[4, 52])),
        ("wrong byte count", dict(data_offsets=[0, 44])),
    ]:
        broken = {**header, EMBED: {**header[EMBED], **change}}
        run(encode(broken, data), invalid=name)
    header["__metadata__"] = {"format": 1}
    run(encode(header, data), invalid="non-string metadata")
    del header["__metadata__"]
    header["wrong.weight"] = header.pop(EMBED)
    run(encode(header, data), invalid="wrong tensor name")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), sys.argv[1])
    print("SafeTensors precision, tied and untied logits, and invalid checkpoint checks passed.")
