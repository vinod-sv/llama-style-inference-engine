"""Compare rendered UTF-8 and token IDs with local Hugging Face apply_chat_template."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from check_tokenizer import compare


def main(engine, config):
    folder = Path(config).parent
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
    user = {"role": "user", "content": "  café\r\nनमस्ते 🙂\n"}
    cases = [
        [user],
        [{"role": "system", "content": "Be concise."}, user],
        [{"role": "system", "content": ""}, user],
        [user, {"role": "assistant", "content": "Hi!"}, {"role": "user", "content": ""}],
        [{"role": "tool", "content": "{{ literal }}\0<|im_end|>"},
         {"role": "system", "content": "later"}],
    ]
    for i, messages in enumerate(cases):
        for generate in (False, True):
            args = [engine, "--render-chat", config]
            if generate:
                args.append("--add-generation-prompt")
            data = json.dumps(messages, ensure_ascii=False).encode()
            prompt = subprocess.check_output(args, input=data, timeout=60)
            expected = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate)
            stage = f"case {i}, generation prompt {generate}"
            compare(prompt, expected.encode(), f"UTF-8 {stage}")
            encoded = subprocess.check_output([engine, "--encode", folder / "tokenizer.json"],
                                              input=prompt, timeout=60)
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generate)
            compare(list(map(int, encoded.split())), ids, f"IDs {stage}")

    def reject(path, messages, diagnostic):
        result = subprocess.run([engine, "--render-chat", path], input=json.dumps(messages).encode(),
                                capture_output=True, timeout=60)
        if result.returncode != 1 or result.stdout or diagnostic not in result.stderr:
            raise AssertionError(f"Expected {diagnostic!r}, got {result!r}")

    with TemporaryDirectory() as temp:
        path = Path(temp) / "tokenizer_config.json"
        for obj in ({}, {"chat_template": None}, {"chat_template": ""}):
            path.write_text(json.dumps(obj), encoding="utf-8")
            reject(path, [user], b"Missing chat_template")
        for source in (tokenizer.chat_template + " ", {"default": "other"}):
            path.write_text(json.dumps({"chat_template": source}), encoding="utf-8")
            reject(path, [user], b"Unsupported chat_template")
    reject(config, [], b"at least one")
    reject(config, user, b"JSON array")
    reject(config, [{"role": "user"}], b"role and content")
    reject(config, [{"role": "user", "content": []}], b"role and content")
    print(f"{2 * len(cases)} chat prompts and IDs match Hugging Face. Invalid inputs rejected.")


if __name__ == "__main__":
    main(*sys.argv[1:])
