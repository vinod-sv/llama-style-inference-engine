"""Compare last-token logits against Hugging Face Transformers on a local checkpoint."""

import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM


engine, config_path, weights_path, *extra = sys.argv[1:]
ids = [1, 314, 159, 265, 314]
if extra:
    tokenizer_path, = extra
    tokenizer = AutoTokenizer.from_pretrained(Path(tokenizer_path).parent, local_files_only=True)
    prompt = "The capital of France is"
    encoded = subprocess.check_output([engine, "--encode", tokenizer_path], input=prompt.encode())
    ids = list(map(int, encoded.split()))
    assert ids == tokenizer.encode(prompt)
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
if extra:
    prediction = str(actual.argmax().item()).encode()
    decoded = subprocess.check_output([engine, "--decode", tokenizer_path], input=prediction).decode()
    assert decoded == tokenizer.decode([expected.argmax().item()])
    print(f"Prompt and prediction: {prompt + decoded!a}")
print(f"{actual.numel()} logits match Transformers. Max absolute error "
      f"{(actual - expected).abs().max():.6g}, next ID {actual.argmax()}.")
