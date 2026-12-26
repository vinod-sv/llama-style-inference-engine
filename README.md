# Transformer inference engine

We set out to generate text from a pretrained Llama-style model in C++ and
understand each step from the input prompt to the next token. The engine runs
on the CPU using FP32 arithmetic. It loads existing weights, so you can run
inference without training a model or installing Python.

The project has two ways to explore the same decoder. A [tiny built-in
model](cpp/examples/demo_model.cpp) makes intermediate values easy to inspect and compare
with PyTorch. For real text generation, the tested checkpoint is
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
Its tokenizer and chat template are model-specific. Other Llama-style
checkpoints may need changes to the loader or prompt formatting.

## Repository layout

The [C++ implementation](cpp/) has its own build, source code, tests,
examples and profiling tools. The [Python checks](tests/),
[benchmarks](benchmarks/) and [checkpoints](checkpoints/) live at the
repository root so other implementations can use the same inputs and
reference results.

## Build and try the demo

Run these commands from the repository root in **Developer PowerShell for
Visual Studio** with the C++ tools, Windows SDK (including ICU), CMake 3.20+
and Ninja installed. The project itself requires CMake 3.16+, while the
CTest command below uses `--test-dir`. CMake uses an installed nlohmann_json 3.11+ package or
downloads a hash-checked header on first configure. The server also downloads
the pinned [cpp-httplib header](https://github.com/yhirose/cpp-httplib/releases/tag/v0.72.0)
with a SHA-256 check. Add `-DBUILD_SERVER=OFF` for a CLI-only build.

```powershell
cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$PWD/build/cpp/Release"
cmake --build build/cpp
$engine = '.\build\cpp\Release\transformer_inference_engine.exe'
& $engine --logits
```

The demo prints four rows of logits, one per input token, with three scores
per row. Try `--qkv`, `--rope` or `--attention` in place of `--logits` to
inspect earlier stages. No checkpoint files are needed for these commands.

## Inspect a GGUF file

Pass a local little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
file to the engine. This command reads the directory without loading the weights.

```powershell
& $engine --inspect-gguf checkpoints/model.gguf
```

The inspector prints scalar metadata, array types and counts, and each tensor's
dimensions in GGML order (innermost first). Add the tensor's `offset` to
`data_offset` to get its file position. The reported byte count excludes
alignment padding. For example, one Q8_0 block stores 32 weights in 34 bytes,
including a two-byte scale.

The [reader](cpp/src/loaders/gguf/gguf.cpp) checks bounds, alignment and overlap
for F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K and Q6_K. Unsupported tensor types
produce an error. The [GGUF tests](cpp/tests/check_gguf.cpp) build small
fixtures in memory.

## Download the model once

The repository includes the [model configuration](checkpoints/SmolLM2-135M-Instruct/config.json).
Keep the weights and tokenizer files beside `config.json` so they survive
clean builds. Git ignores the downloads. If you already have these files
in `build/`, move them into the directory below before running the loop.

```powershell
$base = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main'
$dir = 'checkpoints/SmolLM2-135M-Instruct'
foreach ($file in 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json') {
    if (!(Test-Path "$dir/$file")) {
        curl.exe -fSL "$base/$file" -o "$dir/$file.part"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
        Move-Item "$dir/$file.part" "$dir/$file"
    }
}
```

All three generation modes default to `checkpoints/SmolLM2-135M-Instruct`
relative to the working directory. Use `--model-dir` to select a different
location. Individual paths passed with `--config`, `--weights`, `--tokenizer`
or `--tokenizer-config` (chat only) take precedence regardless of option order.

## Run a floating-point GGUF checkpoint

The [GGUF loader](cpp/src/loaders/gguf/checkpoint.cpp) reads Llama configuration
and weights from a single file. It widens F16 and BF16 to FP32 and rearranges
the query and key rows for the decoder's split-half rotary embeddings.
Quantized matrices stay packed by default. The loader supports Q8_0, Q4_0,
Q4_1, Q5_0, Q4_K and Q6_K. Q5_K is supported by inspection only.

For SmolLM2, keep the matching `tokenizer.json` and (for chat)
`tokenizer_config.json` from the previous section. The engine summarizes
GGUF tokenizer arrays during inspection and uses the external files for text.
The [F16 checkpoint](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-f16.gguf)
is about 270 MB.

```powershell
$dir = 'checkpoints/SmolLM2-135M-Instruct'
$gguf = "$dir/SmolLM2-135M-Instruct-f16.gguf"
if (!(Test-Path $gguf)) {
    curl.exe -fSL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf' -o "$gguf.part"
    if ($LASTEXITCODE -ne 0) { throw "GGUF download failed" }
    Move-Item "$gguf.part" $gguf
}
& $engine --inspect-gguf $gguf
& $engine --complete "The capital of France is" --gguf $gguf --max-new-tokens 1
& $engine --chat "What is gravity?" --gguf $gguf
```

Use `--gguf FILE` after the prompt or after `--interactive`. It replaces
`--config` and `--weights`. For token IDs alone, `--gguf-logits FILE ID...`
prints last-token logits without opening any tokenizer files.

The [comparison](tests/check_gguf.py) runs on generated fixtures with
`python tests/check_gguf.py $engine`. Add `$gguf $dir` to compare the two
SmolLM2 checkpoints on logits, greedy completion and chat.

## Run a quantized GGUF checkpoint

The loader reorders whole packed Q/K rows for rotary embeddings. The
[projection kernel](cpp/src/ops/linear.cpp) unpacks one block into FP32
scratch space and reuses it across the prompt. The embedding lookup only
unpacks the requested rows. Accumulation, activations and KV cache stay FP32.
Use `--gguf-expanded FILE` in place of `--gguf FILE` to expand all weights
at load time for comparison.

| Tensor type | Weights | Bytes per block | [Reconstructed weight](cpp/src/loaders/gguf/quantized.cpp) |
|---|---:|---:|---|
| Q8_0 | 32 | 34 | FP16 scale × signed byte |
| Q4_0 | 32 | 18 | FP16 scale × (nibble − 8) |
| Q4_1 | 32 | 20 | FP16 scale × nibble + FP16 minimum |
| Q5_0 | 32 | 22 | FP16 scale × (5-bit code − 16) |
| Q4_K | 256 | 144 | Group step × 4-bit code − group offset |
| Q6_K | 256 | 210 | Block scale × signed group scale × (6-bit code − 32) |

In Q4_0 and Q4_1, the low nibbles of the 16 packed bytes give weights
0–15 and the high nibbles give weights 16–31. The file name describes the
main format. For example, the [SmolLM2 Q4_0 file](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-Q4_0.gguf)
contains 207 Q4_0 tensors, three Q4_1 tensors, one Q8_0 embedding table and
61 F32 tensors. It uses about 92 MB on disk versus 145 MB for Q8_0 and
271 MB for F16. Keep the matching tokenizer files in the checkpoint directory.

The [SmolLM2 Q4_K_M file](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-Q4_K_M.gguf)
uses 166 Q5_0, 15 Q8_0, 16 Q4_K, 14 Q6_K and 61 F32 tensors.
Q4_K_M is a mix of tensor types. Inspect each file before assuming a particular mix.

```powershell
$format = 'Q4_K_M' # or Q4_0 or Q8_0
$file = "SmolLM2-135M-Instruct-$format.gguf"
$quant = "checkpoints/SmolLM2-135M-Instruct/$file"
if (!(Test-Path $quant)) {
    curl.exe -fSL "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/$file" -o "$quant.part"
    if ($LASTEXITCODE -ne 0) { throw "GGUF download failed" }
    Move-Item "$quant.part" $quant
}
& $engine --complete "The capital of France is" --gguf $quant --max-new-tokens 8
& $engine --interactive --gguf $quant
```

The generated fixtures in `tests/check_gguf.py` compare packed and expanded logits against
independently expanded FP32 weights. For the real SmolLM2 checkpoint, use
llama.cpp's tools on your PATH to expand the same file (about 540 MB extra).

```powershell
llama-quantize --allow-requantize --pure $quant build/reference-f32.gguf F32
python tests/check_gguf_completion.py $engine llama-completion $quant build/reference-f32.gguf
```

The check requires identical last-token logits for `--gguf-logits`,
`--gguf-logits-expanded` and the independent FP32 export. It compares
greedy text with llama.cpp running the FP32 export and
reports native llama.cpp quantized output separately. Different arithmetic in
quantized kernels can change the greedy continuation.

### Compare packed and expanded inference

Run the same chat benchmark in both modes. Each command loads one model.

```powershell
python benchmarks/benchmark_chat.py $engine --gguf $quant
python benchmarks/benchmark_chat.py $engine --gguf-expanded $quant
```

In one Windows Release test with SmolLM2 Q4_K_M, peak process working set
was 114 MiB packed and 529 MiB expanded. Each process answered
"What is gravity?" four times with a reset between requests, 34 prompt tokens
and eight generated tokens. This was a process-level measurement, not a
steady-state allocation profile. Timings from that run were affected by
system load and are omitted. Repeat the benchmark above to compare speed.

## Generate text

```powershell
$engine = '.\build\cpp\Release\transformer_inference_engine.exe'

# Continue a raw prompt. The expected next token is " Paris".
& $engine --complete "The capital of France is" --max-new-tokens 1

# Ask a single question using the model's chat template.
& $engine --chat "What is gravity?" --system "Explain in simple terms."

# Keep the model loaded for a conversation.
& $engine --interactive --max-new-tokens 64

# Select the checkpoint explicitly.
& $engine --model-dir checkpoints/SmolLM2-135M-Instruct --interactive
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

## Serve SmolLM2 locally

Start the server from the repository root after downloading the checkpoint.
It loads the weights once. Press Ctrl+C in the server terminal to stop it.

```powershell
$server = '.\build\cpp\Release\transformer_inference_server.exe'
& $server --port 8080
```

The default is SafeTensors. Add `--gguf $gguf` for F16 or `--gguf $quant` for packed inference.
All use the SmolLM2 tokenizer files from `--model-dir`.
The server binds to `127.0.0.1` only and has no authentication. Keep it local.

From another terminal, try a short chat request.

```powershell
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/health"
$model = (Invoke-RestMethod "$base/v1/models").data[0].id
$body = @{
    model = $model
    messages = @(@{role='user'; content='What is the capital of France?'})
    max_tokens = 16
    temperature = 0
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType application/json -Body $body
$reply.choices[0].message.content
```

The server implements a text-only subset of the OpenAI API. Send the full
message history with each chat request. For raw completions, POST a string
`prompt` instead of `messages` to `/v1/completions`. Both endpoints accept
`stream: true` for server-sent events ending in `[DONE]`. Use
`stream_options.include_usage` for a final token-count event. Generation
defaults to greedy decoding and 64 new tokens, capped by remaining context.
Supported options include `max_tokens`, `max_completion_tokens`, `temperature`,
`top_p`, `top_k`, `seed` and up to four stop strings.

The server serializes generation and uses a fresh KV cache for each request.
It supports a single response per request. Tool calls and images are unsupported.
Run `python tests/check_server.py $server` to test a temporary server on a free port.
Append `--gguf $gguf` to repeat the checks with GGUF.

### Connect Pi

Merge the `local-cpp` entry into the existing `providers` object in
[`~/.pi/agent/models.json`](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/models.md).
The API key is a local placeholder.

```json
{
  "providers": {
    "local-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{
        "id": "SmolLM2-135M-Instruct",
        "name": "SmolLM2 135M (local C++)",
        "input": ["text"],
        "reasoning": false,
        "contextWindow": 8192,
        "maxTokens": 256
      }]
    }
  }
}
```

Use Pi in text-only mode with a short system prompt. Omit `-p` and the question
for an interactive session.

```powershell
pi --model local-cpp/SmolLM2-135M-Instruct --no-tools --no-mcp --no-extensions --no-context-files --no-skills --system-prompt "Answer in one short sentence." -p "What is the capital of France?"
```

## Interactive inference statistics

Interactive chat prints per-turn statistics to stderr when stdin, stdout and
stderr are terminals. Use `--no-stats` to hide them or `--stats` to include
them with redirected streams.

Time to first token (TTFT) runs from turn submission through the first sample,
including prompt formatting and tokenization. Replies still print as a whole.
Prefill measures the uncached prompt tokens through that first sample. Decode
measures subsequent steps, so a one-token reply has zero decode steps.
Remaining context counts the full active prompt and all sampled tokens,
including any end-of-sequence token.

Run `python benchmarks/benchmark_chat.py $engine` from the repository root with the
default SmolLM2-135M-Instruct checkpoint. The script asks "What is gravity?"
and "Explain it to a child." with greedy decoding and eight tokens per reply.
It resets history between pairs, checks token IDs against the warm-up, and
reports medians over five measured pairs. Model loading is excluded.

Example FP32 baseline on an Intel Core i7-13620H, Windows x64, MSVC 19.52
Release, single-threaded. Compare on the same machine under similar load.

| Turn | Prompt tokens | Reused | Prefill tok/s | Decode tok/s | TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 34 | 0 | 22.44 | 16.06 | 1515.47 |
| Follow-up | 59 | 41 | 21.90 | 16.17 | 822.38 |

## Verify the engine

```powershell
# Six C++ tests that work without downloaded weights.
ctest --test-dir build/cpp --output-on-failure

# After downloading the model, check multi-turn generation and cache reuse.
.\build\cpp\Release\check_conversation.exe
```

For numerical comparisons, [check_decoder_stages.py](tests/check_decoder_stages.py)
checks the demo against PyTorch and [check_text_generation.py](tests/check_text_generation.py)
compares the real checkpoint with Hugging Face Transformers. The optional Python checks require PyTorch,
SafeTensors and Transformers (tested with version 4.57.6).

```powershell
python tests/check_decoder_stages.py $engine
python tests/check_text_generation.py $engine
```

## Adding another checkpoint format

Implement [ModelLoader](cpp/src/loaders/model_loader.h) to supply an FP32 model, a tokenizer
and a chat template. Raw completion skips the template. The current
[SafeTensors loader](cpp/src/loaders/safetensors/checkpoint.cpp) reads a Hugging Face directory and uses
[SmolLM2 text processing](cpp/src/tokenizer/smollm2.h). [check_loader.cpp](cpp/tests/check_loader.cpp)
shows how to use a different loader and tokenizer with the same conversation code.

Both loaders map their tensors to the decoder's existing Llama layout.

## Follow a prompt through the code

1. [main.cpp](cpp/src/main.cpp) selects the CLI mode. [chat_template.cpp](cpp/src/tokenizer/chat_template.cpp)
   formats chat messages and [tokenizer.cpp](cpp/src/tokenizer/tokenizer.cpp) converts text to IDs.
2. [SafeTensors](cpp/src/loaders/safetensors/checkpoint.cpp) or [GGUF](cpp/src/loaders/gguf/checkpoint.cpp)
   loads the weights. [model.cpp](cpp/src/model/model.cpp)
   embeds the prompt, runs the decoder layers and computes vocabulary scores.
3. [decoder_layer.cpp](cpp/src/model/decoder_layer.cpp) connects RMSNorm, rotary position
   embeddings, [grouped-query attention](cpp/src/ops/attention.cpp) and the SwiGLU feed-forward network.
4. [sampler.cpp](cpp/src/inference/sampler.cpp) selects the next token. [conversation.cpp](cpp/src/inference/conversation.cpp)
   manages turn history and reuses cached attention keys and values when the
   processed prompt prefix matches.
