"""Compare one persistent engine session with fresh FP32 Transformers runs."""

import json
from pathlib import Path
import re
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
    args = [engine, "--interactive", "--max-new-tokens", "2", "--system", system, "--show-ids"]
    result = subprocess.run(
        args,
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

    # Force the first sampled token to end the reply before the two-token budget.
    eos = int(lines[1].split()[0])
    prompt_size = len(lines[0].split())
    limit = prompt_size + 2
    with TemporaryDirectory() as temp:
        path = Path(temp) / "config.json"
        settings = json.loads((directory / "config.json").read_text())
        settings["eos_token_id"] = [config.eos_token_id, eos]
        path.write_text(json.dumps(settings))
        options = [*args, "--config", path, "--context-limit", str(limit), "--stats"]
        for flags in ([], ["--no-stats"]):
            run = subprocess.run(options + flags, input=(first + "\n").encode(),
                                 capture_output=True, timeout=180, check=True)
            output = run.stderr.splitlines()
            compare(output[:2], [lines[0], str(eos).encode()], "early EOS IDs")
            compare(run.stdout, (tokenizer.decode([eos], skip_special_tokens=True) + "\n").encode(),
                    "early EOS text")
            if flags:
                compare(output[2:], [], "suppressed statistics")
            elif len(output) != 3 or not re.fullmatch(
                    rf"\[stats\] prefill {prompt_size} tokens in \d+\.\d+ ms \(\d+\.\d+ tok/s\) "
                    r"\| decode 0 steps in 0\.000 ms \(0\.000 tok/s\) \| TTFT \d+\.\d+ ms "
                    rf"\| reused 0 \| context 1/{limit} left", output[2].decode()):
                raise AssertionError(f"Unexpected early EOS stats: {output[2:]!a}")
    print("Four turns including follow-up, edit and reset match fresh Transformers runs.")


if __name__ == "__main__":
    main(*sys.argv[1:])
