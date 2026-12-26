"""Compare each decoder stage with PyTorch. Pass the path to transformer_inference_engine.exe."""

import math
import subprocess
import sys

import torch
from torch.nn.functional import embedding, linear, rms_norm, scaled_dot_product_attention, silu

# Use the exact weights and token IDs from the C++ example.
table = torch.tensor([[0.5, -1, 2, 1], [-0.5, 1.5, 0, -1], [3, 0, -2.5, 0.5]], dtype=torch.float32)
ids = torch.tensor([2, 0, 2, 1])
expected = embedding(ids, table)


def read_demo(*args):
    rows = subprocess.check_output([sys.argv[1], *args], text=True).splitlines()
    return torch.tensor([list(map(float, row.split())) for row in rows], dtype=torch.float32)


options = (
    "--rmsnorm", "--qkv", "--rope", "--scores", "--weights",
    "--attention", "--o-proj", "--residual", "--post-attention-rmsnorm",
    "--gate", "--up", "--swiglu", "--ffn", "--ffn-residual", "--forward",
    "--final-rmsnorm", "--logits", "--next-token", "--generate N",
)
for args in [("--unknown",), ("--rope", "--scores"), ("--generate",),
             ("--generate", "-1"), ("--generate", "2x")]:
    result = subprocess.run([sys.argv[1], *args], capture_output=True, text=True)
    assert result.returncode != 0 and not result.stdout, args
    assert "Usage:" in result.stderr and all(option in result.stderr for option in options), result.stderr
print("Invalid options and generation counts are rejected with complete usage instructions.")

# A lookup only copies values, so every element should match exactly.
torch.testing.assert_close(read_demo(), expected, rtol=0, atol=0)
print("All four embedding rows match PyTorch exactly.")

# Normalize across the features of each token and share scales across rows.
scale = torch.tensor([1.0, 0.5, 1.5, 1.0], dtype=torch.float32)
attention_input = rms_norm(expected, scale.shape, weight=scale, eps=1e-5)
torch.testing.assert_close(read_demo("--rmsnorm"), attention_input, rtol=1e-6, atol=1e-7)
print("All four pre-attention RMSNorm rows match PyTorch within FP32 tolerance.")

# The demo prints all query rows, then all key rows, then all value rows.
weights = torch.tensor([
    [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 1]],
    [[0, 1, 0, 0], [1, 0, -1, 0], [0, 0, 1, 1], [1, 0, 0, 1]],
    [[1, 0, 0, 0], [0, 1, 1, 0], [-1, 0, 1, 0], [0, 0, 0, 1]],
], dtype=torch.float32)
queries, keys, values = [linear(attention_input, weight) for weight in weights]
expected_qkv = torch.cat([queries, keys, values])
torch.testing.assert_close(read_demo("--qkv"), expected_qkv, rtol=1e-6, atol=1e-7)
print("All query, key, and value rows match PyTorch within FP32 tolerance.")


def rotate(rows):
    # Recompute RoPE positions as the prompt grows.
    positions = torch.arange(len(rows), dtype=torch.float32)
    angles = torch.outer(positions, torch.tensor([1.0, 0.01]))
    rotation = torch.polar(torch.ones_like(angles), angles)
    # Complex multiplication rotates each (first half, second half) pair.
    real, imag = rows.chunk(2, dim=1)
    rotated = torch.complex(real, imag) * rotation
    return torch.cat([rotated.real, rotated.imag], dim=1)


rotated_q, rotated_k = rotate(queries), rotate(keys)
torch.testing.assert_close(read_demo("--rope"), torch.cat([rotated_q, rotated_k]), rtol=1e-6, atol=1e-7)
print("All rotary query and key rows match PyTorch.")

# Compare rotated queries and keys, then mask keys beyond the query's position.
scores = (rotated_q @ rotated_k.T) / math.sqrt(queries.shape[1])
future = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
expected_scores = scores.masked_fill(future, -torch.inf)
torch.testing.assert_close(read_demo("--scores"), expected_scores, rtol=1e-6, atol=1e-7)
print("All causal attention scores and masked positions match PyTorch.")

attention_weights = read_demo("--weights")
expected_weights = torch.softmax(expected_scores, dim=1)
torch.testing.assert_close(attention_weights, expected_weights, rtol=1e-6, atol=1e-7)
torch.testing.assert_close(attention_weights.sum(dim=1), torch.ones(len(ids)), rtol=0, atol=1e-6)
assert torch.all(attention_weights[future] == 0)
torch.testing.assert_close(attention_weights[0], torch.tensor([1., 0., 0., 0.]), rtol=0, atol=0)
print("Attention weights match PyTorch, rows sum to one, and future positions have zero weight.")

# Each query mixes the visible value rows. The first query can only see itself.
attention = read_demo("--attention")
expected_attention = expected_weights @ values
torch.testing.assert_close(attention, expected_attention, rtol=1e-6, atol=1e-7)
torch.testing.assert_close(attention[0], values[0], rtol=1e-6, atol=1e-7)
print("All attention outputs match PyTorch, including the first token's value row.")

# Each output projection row mixes features within one token's attention output.
o_proj = torch.tensor([
    [1, 0, 0, 1],
    [0, 1, -1, 0],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
], dtype=torch.float32)
expected_projection = linear(expected_attention, o_proj)
torch.testing.assert_close(read_demo("--o-proj"), expected_projection, rtol=1e-6, atol=1e-7)
print("All attention output projections match PyTorch.")

# The skip connection carries the original embeddings around the attention branch.
expected_residual = expected + expected_projection
torch.testing.assert_close(read_demo("--residual"), expected_residual, rtol=1e-6, atol=1e-7)
print("All post-attention residual rows match PyTorch.")

# The FFN receives a normalized copy of the residual with its own learned scale.
post_attention_scale = torch.tensor([0.75, 1.25, 0.5, 1.5], dtype=torch.float32)
ffn_input = rms_norm(expected_residual, post_attention_scale.shape, weight=post_attention_scale, eps=1e-5)
torch.testing.assert_close(read_demo("--post-attention-rmsnorm"), ffn_input, rtol=1e-6, atol=1e-7)
print("All post-attention RMSNorm rows match PyTorch.")

# Both projections expand each four-feature row to six intermediate features.
gate_proj = 0.5 * torch.tensor([
    [1, 0, 0, 1], [0, 1, -1, 0], [1, 0, 1, 0],
    [0, -1, 0, 1], [-1, 1, 0, 0], [0, 0, 1, 1],
], dtype=torch.float32)
up_proj = 0.5 * torch.tensor([
    [1, 1, 0, 0], [0, 0, 1, -1], [0, 1, 0, 1],
    [1, 0, -1, 0], [0, 1, 1, 0], [-1, 0, 0, 1],
], dtype=torch.float32)
down_proj = 0.5 * torch.tensor([
    [1, 0, 1, 0, -1, 0], [0, 1, 0, -1, 0, 1],
    [1, -1, 0, 0, 1, 0], [0, 0, 1, 1, 0, -1],
], dtype=torch.float32)
gate = linear(ffn_input, gate_proj)
up = linear(ffn_input, up_proj)
torch.testing.assert_close(read_demo("--gate"), gate, rtol=1e-6, atol=1e-7)
torch.testing.assert_close(read_demo("--up"), up, rtol=1e-6, atol=1e-7)
print("All gate and up projections match PyTorch.")

# SiLU gates each up feature before the down projection restores the hidden width.
swiglu = silu(gate) * up
ffn = linear(swiglu, down_proj)
torch.testing.assert_close(read_demo("--swiglu"), swiglu, rtol=1e-6, atol=1e-7)
torch.testing.assert_close(read_demo("--ffn"), ffn, rtol=1e-6, atol=1e-7)
print("All SwiGLU activations and FFN outputs match PyTorch.")

# Add the FFN output to the unnormalized attention residual.
first_output = expected_residual + ffn
torch.testing.assert_close(read_demo("--ffn-residual"), first_output, rtol=1e-6, atol=1e-7)
print("All FFN residual rows match PyTorch.")


def decoder_layer(hidden, output_weight):
    normalized = rms_norm(hidden, scale.shape, weight=scale, eps=1e-5)
    q, k, v = [linear(normalized, weight) for weight in weights]
    context = scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
    residual = hidden + linear(context, output_weight)
    x = rms_norm(residual, post_attention_scale.shape, weight=post_attention_scale, eps=1e-5)
    activated = silu(linear(x, gate_proj)) * linear(x, up_proj)
    return residual + linear(activated, down_proj)


# Layer two consumes the full first layer output and negates only the attention output weights.
expected_forward = decoder_layer(first_output, -o_proj)
torch.testing.assert_close(read_demo("--forward"), expected_forward, rtol=1e-6, atol=1e-7)
print("The two-layer forward pass matches PyTorch.")

# Apply the model's own scale once after the last decoder layer.
final_scale = torch.tensor([1.25, 0.75, 1.0, 0.5], dtype=torch.float32)
expected_final = rms_norm(expected_forward, final_scale.shape, weight=final_scale, eps=1e-5)
actual_final = read_demo("--final-rmsnorm")
torch.testing.assert_close(actual_final, expected_final, rtol=1e-6, atol=1e-7)
print("All final RMSNorm rows match PyTorch.")

# Each vocabulary row scores one possible next token at every prompt position.
lm_head = torch.tensor([
    [1, 0, -0.5, 0.25],
    [0, 1, 0.5, -1],
    [-0.5, 0.25, 1, 0],
], dtype=torch.float32)
actual_logits = read_demo("--logits")
# Isolate the projection by giving PyTorch the same FP32 inputs as the C++ loop.
torch.testing.assert_close(actual_logits, linear(actual_final, lm_head), rtol=1e-6, atol=1e-7)
# In the full pass, cancellation can leave a small logit sensitive to upstream rounding.
expected_logits = linear(expected_final, lm_head)
torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-6, atol=3e-7)
print("All vocabulary logits match PyTorch.")

# Greedy decoding selects the highest-scoring token at the last prompt position.
expected_token = torch.argmax(expected_logits[-1]).item()
actual_token = subprocess.check_output([sys.argv[1], "--next-token"], text=True).strip()
assert actual_token == str(expected_token), (actual_token, expected_token)
print("The next token ID matches PyTorch argmax.")

# Append each prediction before recomputing both layers over the entire prefix.
prefix = ids.tolist()
for _ in range(5):
    hidden = embedding(torch.tensor(prefix), table)
    for output_weight in (o_proj, -o_proj):
        hidden = decoder_layer(hidden, output_weight)
    last = rms_norm(hidden[-1], final_scale.shape, weight=final_scale, eps=1e-5)
    prefix.append(linear(last, lm_head).argmax().item())

generated = prefix[len(ids):]
for count in (0, 1, len(generated)):
    actual = subprocess.check_output([sys.argv[1], "--generate", str(count)], text=True)
    expected_line = " ".join(map(str, generated[:count])) + "\n"
    assert actual == expected_line, (count, actual, expected_line)
print("Greedy generation matches PyTorch for zero, one and five new tokens.")
