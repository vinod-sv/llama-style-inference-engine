"""Compare one persistent engine session with fresh FP32 Transformers runs."""

from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from check_tokenizer import compare


@torch.inference_mode()
def main(engine):
    directory = Path("checkpoints/SmolLM2-135M-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    config = LlamaConfig.from_json_file(directory / "config.json")
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).float().eval()
    weights = load_file(directory / "model.safetensors")
    weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
    model.load_state_dict(weights)
    del weights

    system = "Reply with one number."
    first = "What is 2 + 2?"
    followup = "Add 1."
    edited = "Add 5."
    commands = [first, followup, "/edit " + edited, "/reset", first, "/exit", "Ignored"]
    result = subprocess.run(
        [engine, "--interactive", "--max-new-tokens", "2", "--system", system, "--show-ids"],
        input=("\n".join(commands) + "\n").encode(), capture_output=True, timeout=360)
    if result.returncode:
        raise AssertionError(result.stderr)
    lines = result.stderr.splitlines()
    if len(lines) != 8:
        raise AssertionError(f"Expected four prompt/reply pairs, got {lines!a}")

    history = [{"role": "system", "content": system}]
    replies = []
    for turn, question in enumerate([first, followup, edited, first]):
        if turn == 2:
            del history[-2:]  # An edit discards both the old question and its reply.
        elif turn == 3:
            del history[1:]  # Reset preserves the configured system message.
        history.append({"role": "user", "content": question})
        ids = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True)
        compare(list(map(int, lines[2 * turn].split())), ids, f"turn {turn + 1} prompt")
        inputs = torch.tensor([ids])
        output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                max_new_tokens=2, use_cache=False)
        generated = output[0, len(ids):].tolist()
        compare(list(map(int, lines[2 * turn + 1].split())), generated, f"turn {turn + 1} reply")
        reply = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        history.append({"role": "assistant", "content": reply})
        replies.append(reply + "\n")
    compare(result.stdout, "".join(replies).encode(), "interactive UTF-8 output")
    print("Four turns including follow-up, edit and reset match fresh Transformers runs.")


if __name__ == "__main__":
    main(*sys.argv[1:])
