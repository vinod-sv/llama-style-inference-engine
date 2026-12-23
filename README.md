# Transformer inference engine

We set out to generate text from a pretrained Llama-style model in C++ and
understand each step from the input prompt to the next token. The engine runs
on the CPU using FP32 arithmetic. It loads existing weights, so you can run
inference without training a model or installing Python.

The project has two ways to explore the same decoder. A [tiny built-in
model](demo_model.cpp) makes intermediate values easy to inspect and compare
with PyTorch. For real text generation, the tested checkpoint is
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
Its tokenizer and chat template are model-specific. Other Llama-style
checkpoints may need changes to the loader or prompt formatting.

## Build and try the demo

Run these commands from the repository root in **Developer PowerShell for
Visual Studio** with the C++ tools, Windows SDK (including ICU), CMake 3.20+
and Ninja installed. The project itself requires CMake 3.16+, while the
CTest command below uses `--test-dir`. CMake uses an installed nlohmann_json 3.11+ package or
downloads a hash-checked header on first configure.

```powershell
cmake -S . -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$PWD/build/Release"
cmake --build build/engine
$engine = '.\build\Release\transformer_inference_engine.exe'
& $engine --logits
```

The demo prints four rows of logits, one per input token, with three scores
per row. Try `--qkv`, `--rope` or `--attention` in place of `--logits` to
inspect earlier stages. No checkpoint files are needed for these commands.

## Download the model once

The repository includes the [model configuration](checkpoints/SmolLM2-135M-Instruct/config.json).
Download the weights and tokenizer files into `build/`, which Git ignores.

```powershell
$base = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main'
foreach ($file in 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json') {
    if (!(Test-Path "build/$file")) {
        curl.exe -fSL "$base/$file" -o "build/$file.part"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
        Move-Item "build/$file.part" "build/$file"
    }
}
```

Keep running the executable from the repository root so it can find these
files. To use different paths, pass `--config`, `--weights`, `--tokenizer`
and, for chat, `--tokenizer-config`.

## Generate text

```powershell
$engine = '.\build\Release\transformer_inference_engine.exe'

# Continue a raw prompt. The expected next token is " Paris".
& $engine --complete "The capital of France is" --max-new-tokens 1

# Ask a single question using the model's chat template.
& $engine --chat "What is gravity?" --system "Explain in simple terms."

# Keep the model loaded for a conversation.
& $engine --interactive --max-new-tokens 64
```

In interactive mode, enter one message per line. Use `/edit TEXT` to replace
the last question and regenerate the answer, `/reset` to clear history while
keeping the system prompt, and `/exit` to quit. History lasts for the session.
If the prompt and reply budget exceed the context window, the engine leaves
the oldest complete turns out of the active prompt.

Generation defaults to greedy decoding and up to 64 new tokens. To sample,
try `--temperature 0.7 --top-k 40 --top-p 0.9 --seed 42`. Add `--show-ids`
to see prompt and reply token IDs on stderr. Both `--complete` and `--chat`
accept `-` in place of the prompt to read UTF-8 text from stdin and write
only the generated text to stdout.

## Verify the engine

```powershell
# Four C++ tests that work without downloaded weights.
ctest --test-dir build/engine --output-on-failure

# After downloading the model, check multi-turn generation and cache reuse.
.\build\Release\check_conversation.exe
```

For numerical comparisons, [check_decoder_stages.py](check_decoder_stages.py)
checks the demo against PyTorch and [check_text_generation.py](check_text_generation.py)
compares the real checkpoint with Hugging Face Transformers. The optional Python checks require PyTorch,
SafeTensors and Transformers (tested with version 4.57.6).

## Follow a prompt through the code

1. [main.cpp](main.cpp) selects the CLI mode. [chat_template.cpp](chat_template.cpp)
   formats chat messages and [tokenizer.cpp](tokenizer.cpp) converts text to IDs.
2. [checkpoint.cpp](checkpoint.cpp) loads the weights. [model.cpp](model.cpp)
   embeds the prompt, runs the decoder layers and computes vocabulary scores.
3. [decoder_layer.cpp](decoder_layer.cpp) connects RMSNorm, rotary position
   embeddings, [grouped-query attention](attention.cpp) and the SwiGLU feed-forward network.
4. [sampler.cpp](sampler.cpp) selects the next token. [conversation.cpp](conversation.cpp)
   manages turn history and reuses cached attention keys and values when the
   processed prompt prefix matches.
