"""Check greedy completion and single-turn chat against the local SmolLM2 checkpoint."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from check_tokenizer import compare


@torch.inference_mode()
def main(engine):
    directory = Path("checkpoints/SmolLM2-135M-Instruct")
    config_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    config = LlamaConfig.from_json_file(config_path)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).float().eval()
    weights = load_file(weights_path)
    if config.tie_word_embeddings:
        weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
    model.load_state_dict(weights)
    del weights

    def check(mode, text, budget, system=None, **overrides):
        args = [engine, mode, text, "--max-new-tokens", str(budget), "--show-ids"]
        if mode == "--chat":
            messages = []
            if system is not None:
                args.extend(["--system", system])
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": text})
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            rendered = subprocess.check_output(
                [engine, "--render-chat", directory / "tokenizer_config.json", "--add-generation-prompt"],
                input=json.dumps(messages).encode(), timeout=60)
            compare(rendered, prompt.encode(), "chat prompt")
        else:
            prompt = text
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inputs = torch.tensor([ids])
        eos = overrides.get("eos_token_id", config.eos_token_id)
        # HF requires an explicit cap to keep prompt plus output inside the context.
        available = overrides.get("max_position_embeddings", config.max_position_embeddings) - len(ids)
        output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                max_new_tokens=min(budget, available), eos_token_id=eos,
                                return_dict_in_generate=True, output_logits=True)
        expected = output.sequences[0, len(ids):].tolist()
        if not overrides:
            raw = subprocess.check_output(
                [engine, "--checkpoint-logits", config_path, weights_path, *map(str, ids)], timeout=180)
            scores = torch.tensor(list(map(float, raw.split())))
            torch.testing.assert_close(scores, output.logits[0][0], atol=1e-3, rtol=1e-5)
            print(f"{mode} max absolute logit error {(scores - output.logits[0][0]).abs().max():.6g}")

        with TemporaryDirectory() as temp:
            if overrides:
                path = Path(temp) / "config.json"
                path.write_text(json.dumps({**json.loads(config_path.read_text()), **overrides}))
                args.extend(["--config", path, "--model-dir", directory])
            result = subprocess.run(args, capture_output=True, timeout=240)
        if result.returncode:
            raise AssertionError(result.stderr)
        prompt_line, generated_line = result.stderr.splitlines()
        compare(list(map(int, prompt_line.split())), ids, f"{mode} prompt IDs")
        compare(list(map(int, generated_line.split())), expected, f"{mode} generated IDs")
        decoded = tokenizer.decode(expected, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        compare(result.stdout, decoded.encode(), f"{mode} decoded text")
        print(f"{mode} {overrides} matched {expected} -> {decoded!a}")
        return ids, expected

    raw = "The capital of France is"
    ids, generated = check("--complete", raw, 3)
    with TemporaryDirectory() as temp:
        result = subprocess.check_output(
            [Path(engine).resolve(), "--model-dir", directory.resolve(), "--complete", raw,
             "--max-new-tokens", "1"], cwd=temp, timeout=60)
        compare(result, tokenizer.decode(generated[:1]).encode(), "explicit model directory")
    check("--chat", "What is 2 + 2?", 8, system="Reply with only the number.")
    check("--chat", "What is gravity? 🌍", 3)
    stdin = "café\r\nनमस्ते".encode()
    result = subprocess.run([engine, "--complete", "-", "--max-new-tokens", "0", "--show-ids"],
                            input=stdin, capture_output=True, check=True, timeout=60)
    prompt_line, reply_line = result.stderr.splitlines()
    compare(list(map(int, prompt_line.split())), tokenizer.encode(stdin.decode()), "stdin IDs")
    assert not reply_line and not result.stdout
    for args in [("--chat",), ("--complete", "a", "--system", "x"),
                 ("--complete", "a", "--max-new-tokens", "-1"), ("--complete", "")]:
        result = subprocess.run([engine, *args], capture_output=True, timeout=60)
        assert result.returncode == 1 and result.stderr and not result.stdout, args
    # Force early stops deterministically, independent of how long a chat reply runs.
    check("--complete", raw, 4, eos_token_id=[config.eos_token_id, generated[0]])
    check("--complete", raw, 4, max_position_embeddings=len(ids) + 2)


if __name__ == "__main__":
    main(*sys.argv[1:])
