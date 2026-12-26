"""Compare check_heads.exe with PyTorch for MHA, GQA and multi-query attention."""

import math
import subprocess
import sys

import torch
import torch.nn.functional as F


def weights(rows, cols, seed):
    values = []
    for _ in range(rows * cols):
        seed = (1664525 * seed + 1013904223) % 2**32
        values.append(((seed >> 24) - 128) / 512)
    return torch.tensor(values).view(rows, cols)


ids = torch.tensor([2, 0, 2, 7, 3, 1, 10])
width, heads, dim = 36, 9, 4
angles = torch.outer(torch.arange(len(ids)).float(), torch.tensor([1., .01]))
rotation = torch.polar(torch.ones_like(angles), angles)


def rotate(x):
    # Split each four-feature head into two real and two imaginary components.
    real, imag = x.chunk(2, dim=-1)
    z = torch.complex(real, imag) * rotation
    return torch.cat([z.real, z.imag], dim=-1)


def reference(kv_heads):
    x = F.embedding(ids, weights(11, width, 1))
    for seed in (10, 17):
        norm = F.rms_norm(x, (width,), eps=1e-5)

        def project(n, index):
            return F.linear(norm, weights(n * dim, width, index)).view(len(ids), n, dim).transpose(0, 1)

        q = rotate(project(heads, seed))
        k = rotate(project(kv_heads, seed + 1)).repeat_interleave(heads // kv_heads, dim=0)
        v = project(kv_heads, seed + 2).repeat_interleave(heads // kv_heads, dim=0)
        if seed == 10:
            scores = q @ k.transpose(-1, -2) / math.sqrt(dim)
            scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(attended.transpose(0, 1).reshape(-1, width), weights(width, width, seed + 3))
        norm = F.rms_norm(x, (width,), eps=1e-5)
        gate = F.silu(F.linear(norm, weights(48, width, seed + 4)))
        up = F.linear(norm, weights(48, width, seed + 5))
        x = x + F.linear(gate * up, weights(width, 48, seed + 6))
    logits = F.linear(F.rms_norm(x, (width,), eps=1e-5), weights(11, width, 2))
    return scores.transpose(0, 1), logits


rows = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())


def check(expected):
    actual = torch.tensor(list(map(float, next(rows).split()))).reshape_as(expected)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


for count in (9, 3, 1):
    scores, logits = reference(count)
    check(scores)
    check(logits)
    for row in logits:
        check(row)
    for row in logits[[2, 5, 6]]:
        check(row)
    print(f"9 query heads, {count} KV heads: scores and full, cached and chunked logits match PyTorch.")
assert next(rows, None) is None
