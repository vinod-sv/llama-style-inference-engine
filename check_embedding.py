"""Run with a PyTorch-enabled Python and the path to the built embedding_demo."""

import subprocess
import sys

import torch
from torch.nn.functional import embedding

# Use the exact weights and token IDs from the C++ example.
table = torch.tensor([[0.5, -1, 2], [-0.5, 1.5, 0], [3, 0, -2.5]], dtype=torch.float32)
ids = torch.tensor([2, 0, 2, 1])
expected = embedding(ids, table)

rows = subprocess.check_output([sys.argv[1]], text=True).splitlines()
actual = torch.tensor([list(map(float, row.split())) for row in rows], dtype=torch.float32)
# A lookup only copies values, so every element should match exactly.
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
print("All four embedding rows match PyTorch exactly.")
