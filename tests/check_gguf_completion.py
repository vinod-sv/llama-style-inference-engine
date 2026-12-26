"""Check GGUF dequantization against llama.cpp's F32 export and compare greedy outputs."""

import argparse
import subprocess


def reference_text(reference, gguf, prompt, tokens):
    output = subprocess.run(
        [reference, "-m", gguf, "-p", prompt, "-n", str(tokens), "--temp", "0",
         "-ngl", "0", "-c", "128", "--no-conversation", "--no-display-prompt",
         "--no-warmup", "--simple-io", "-ctk", "f32", "-ctv", "f32"],
        capture_output=True, check=True,
    )
    # llama-completion prints trailing line breaks. Leading spaces belong to the model.
    return output.stdout.rstrip(b"\r\n")


def compare(engine, reference, gguf, expanded, prompt, tokens):
    result = subprocess.run(
        [engine, "--complete", prompt, "--gguf", gguf, "--max-new-tokens", str(tokens),
         "--temperature", "0", "--show-ids"],
        capture_output=True, check=True,
    )
    prompt_ids, generated_ids = result.stderr.decode().splitlines()
    # Hold the decoder fixed to isolate weight conversion from kernel arithmetic.
    def logits(path, mode="--gguf-logits"):
        row = subprocess.check_output([engine, mode, path, *prompt_ids.split()])
        return row.split()

    row = logits(gguf)
    if row != logits(gguf, "--gguf-logits-expanded"):
        raise AssertionError(f"{prompt!r}: packed and expanded logits differ")
    if len(row) != 49152 or row != logits(expanded):
        raise AssertionError(f"{prompt!r}: quantized and llama.cpp-expanded F32 logits differ")
    actual = result.stdout.rstrip(b"\r\n")
    target = reference_text(reference, expanded, prompt, tokens)
    if not actual or actual != target:
        raise AssertionError(f"{prompt!r}: engine {actual!r}, llama.cpp {target!r}")
    print(f"{prompt!r}: {len(row)} logits identical, FP32 completion {actual.decode()!r} "
          f"(engine IDs {generated_ids})")
    # Native quantized kernels can select a different continuation near a tie.
    native = reference_text(reference, gguf, prompt, tokens)
    if not native:
        raise AssertionError("Empty native llama.cpp response")
    print(f"Native llama.cpp: {native.decode()!r} (exact match: {native == actual})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("llama_completion")
    parser.add_argument("gguf")
    parser.add_argument("expanded_f32", help="F32 export of the same quantized file from llama-quantize")
    args = parser.parse_args()
    for text in ("The capital of France is", "The first three prime numbers are"):
        compare(args.engine, args.llama_completion, args.gguf, args.expanded_f32, text, 8)
