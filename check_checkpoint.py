"""Compare last-token logits against Hugging Face Transformers on a local checkpoint."""

import subprocess
import sys

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM


engine, config_path, weights_path = sys.argv[1:]
ids = [1, 314, 159, 265, 314]
output = subprocess.check_output(
    [engine, "--checkpoint-logits", config_path, weights_path, *map(str, ids)], text=True
)
actual = torch.tensor(list(map(float, output.split())))

config = LlamaConfig.from_json_file(config_path)
config._attn_implementation = "eager"
model = LlamaForCausalLM(config).float().eval()
weights = load_file(weights_path)
if config.tie_word_embeddings:
    weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
model.load_state_dict(weights)
with torch.inference_mode():
    expected = model(torch.tensor([ids]), use_cache=False).logits[0, -1]

torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-5)
assert actual.argmax() == expected.argmax()
print(f"{actual.numel()} logits match Transformers. Max absolute error "
      f"{(actual - expected).abs().max():.6g}, next ID {actual.argmax()}.")
