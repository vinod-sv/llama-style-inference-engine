"""Run with a PyTorch-enabled Python and the path to the built embedding_demo."""

import math
import subprocess
import sys

import torch
from torch.nn.functional import embedding, linear, rms_norm

# Use the exact weights and token IDs from the C++ example.
table = torch.tensor([[0.5, -1, 2], [-0.5, 1.5, 0], [3, 0, -2.5]], dtype=torch.float32)
ids = torch.tensor([2, 0, 2, 1])
expected = embedding(ids, table)


def read_demo(*args):
    rows = subprocess.check_output([sys.argv[1], *args], text=True).splitlines()
    return torch.tensor([list(map(float, row.split())) for row in rows], dtype=torch.float32)


# A lookup only copies values, so every element should match exactly.
torch.testing.assert_close(read_demo(), expected, rtol=0, atol=0)
print("All four embedding rows match PyTorch exactly.")

# Normalize across the three features of each token and share scales across rows.
scale = torch.tensor([1.0, 0.5, 1.5], dtype=torch.float32)
attention_input = rms_norm(expected, (3,), weight=scale, eps=1e-5)
torch.testing.assert_close(read_demo("--rmsnorm"), attention_input, rtol=1e-6, atol=1e-7)
print("All four pre-attention RMSNorm rows match PyTorch within FP32 tolerance.")

# The demo prints all query rows, then all key rows, then all value rows.
weights = torch.tensor([
    [[1, 0, 1], [0, 1, 0], [1, 1, 0]],
    [[0, 1, 0], [1, 0, -1], [0, 0, 1]],
    [[1, 0, 0], [0, 1, 1], [-1, 0, 1]],
], dtype=torch.float32)
queries, keys, values = [linear(attention_input, weight) for weight in weights]
expected_qkv = torch.cat([queries, keys, values])
torch.testing.assert_close(read_demo("--qkv"), expected_qkv, rtol=1e-6, atol=1e-7)
print("All query, key, and value rows match PyTorch within FP32 tolerance.")

# Compare every query-key pair, then mask keys beyond the query's position.
scores = (queries @ keys.T) / math.sqrt(queries.shape[1])
future = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
expected_scores = scores.masked_fill(future, -torch.inf)
torch.testing.assert_close(read_demo("--scores"), expected_scores, rtol=1e-6, atol=1e-7)
print("All causal attention scores and masked positions match PyTorch.")
