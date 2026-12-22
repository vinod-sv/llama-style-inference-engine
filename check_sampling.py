"""Compare demo sampling probabilities with PyTorch and check seeded generation."""

import subprocess
import sys

import torch


def run(*args):
    return subprocess.check_output([sys.argv[1], *args], text=True).split()


def reference(logits, temperature, k, p):
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(0, logits.argmax(), 1.0)
    scores = logits / temperature
    if 0 < k < scores.numel():
        scores[scores < scores.topk(k).values[-1]] = -torch.inf
    if p < 1:
        ordered, ids = scores.sort(descending=True, stable=True)
        # Keep the token that first brings the cumulative probability to p.
        cutoff = torch.searchsorted(ordered.softmax(0).cumsum(0), p)
        scores[ids[cutoff + 1:]] = -torch.inf
    return scores.softmax(0)


logits = torch.tensor(list(map(float, run("--logits")[-3:])), dtype=torch.float64)
for t, k, p in [(0, 0, 1), (1, 0, 1), (0.5, 0, 1), (2, 2, 1), (2, 99, 1),
                (2, 0, 0.85), (3, 2, 0.48), (3, 2, 0.8), (1e-6, 0, 1)]:
    values = run("--probabilities", "--temperature", str(t), "--top-k", str(k), "--top-p", str(p))
    actual = torch.tensor(list(map(float, values)), dtype=torch.float64)
    torch.testing.assert_close(actual, reference(logits, t, k, p), rtol=1e-6, atol=1e-8)

greedy = run("--generate", "5")
assert greedy == run("--generate", "5", "--temperature", "2", "--top-k", "1")
assert greedy == run("--generate", "5", "--temperature", "2", "--top-p", "0.1")
args = ("--generate", "32", "--temperature", "4", "--seed")
sample = run(*args, "42")
assert len(sample) == 32 and set(sample) <= {"0", "1", "2"}
assert sample == run(*args, "42") and sample != run(*args, "43")

for bad in ["--temperature", "--temperature -1", "--temperature nan", "--temperature inf",
            "--top-k -1", "--top-k 2x", "--top-p 0", "--top-p 1.1", "--top-p nan",
            "--seed -1", "--seed 4294967296", "--unknown 1"]:
    result = subprocess.run([sys.argv[1], "--generate", "1", *bad.split()], capture_output=True)
    assert result.returncode != 0 and not result.stdout, bad
print("Sampling probabilities match PyTorch. Seed, filter and invalid argument checks passed.")
