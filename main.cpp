#include "model.h"

#include <charconv>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <utility>

// Fixed weights stand in for a checkpoint. Keep them in sync with check_decoder_stages.py.
Model make_demo_model() {
    ModelConfig config{3, 4, 6};  // Three vocabulary entries, four hidden features, six FFN features.
    std::vector<float> embedding_weights = {
         0.5f, -1.0f,  2.0f,  1.0f,  // token 0
        -0.5f,  1.5f,  0.0f, -1.0f,  // token 1
         3.0f,  0.0f, -2.5f,  0.5f,  // token 2
    };
    std::vector<DecoderLayerWeights> layers(2);
    auto& layer = layers.front();
    layer.pre_attention_rmsnorm_scale = {1.0f, 0.5f, 1.5f, 1.0f};
    layer.post_attention_rmsnorm_scale = {0.75f, 1.25f, 0.5f, 1.5f};
    // Each row of W defines one output feature. linear() computes X @ W.T.
    // Q, K and V project normalized token rows. O projects the weighted sum of V.
    layer.q_proj = {1, 0, 1, 0,
                    0, 1, 0, 1,
                    1, 1, 0, 0,
                    0, 0, 0, 1};
    layer.k_proj = {0, 1, 0, 0,
                    1, 0, -1, 0,
                    0, 0, 1, 1,
                    1, 0, 0, 1};
    layer.v_proj = {1, 0, 0, 0,
                    0, 1, 1, 0,
                    -1, 0, 1, 0,
                    0, 0, 0, 1};
    layer.o_proj = {1, 0, 0, 1,
                    0, 1, -1, 0,
                    1, 0, 1, 0,
                    0, 1, 0, 1};
    layer.gate_proj = {1, 0, 0, 1,
                       0, 1, -1, 0,
                       1, 0, 1, 0,
                       0, -1, 0, 1,
                       -1, 1, 0, 0,
                       0, 0, 1, 1};
    layer.up_proj = {1, 1, 0, 0,
                     0, 0, 1, -1,
                     0, 1, 0, 1,
                     1, 0, -1, 0,
                     0, 1, 1, 0,
                     -1, 0, 0, 1};
    layer.down_proj = {1, 0, 1, 0, -1, 0,
                       0, 1, 0, -1, 0, 1,
                       1, -1, 0, 0, 1, 0,
                       0, 0, 1, 1, 0, -1};
    for (auto* projection : {&layer.gate_proj, &layer.up_proj, &layer.down_proj}) {
        for (float& weight : *projection) {
            weight *= 0.5f;
        }
    }
    // Negate only the second layer's attention output weights so the reference check
    // can detect running the first layer twice or reversing the layer order.
    layers[1] = layer;
    for (float& weight : layers[1].o_proj) {
        weight = -weight;
    }
    std::vector<float> final_rmsnorm_scale = {1.25f, 0.75f, 1.0f, 0.5f};
    std::vector<float> lm_head = {
         1.0f, 0.0f, -0.5f,  0.25f,  // token 0
         0.0f, 1.0f,  0.5f, -1.0f,   // token 1
        -0.5f, 0.25f, 1.0f,  0.0f,   // token 2
    };
    return Model(config, std::move(embedding_weights), std::move(layers),
                 std::move(final_rmsnorm_scale), std::move(lm_head));
}

void print_rows(const std::vector<float>& rows, std::size_t width) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i] << ((i + 1) % width == 0 ? '\n' : ' ');
    }
}

int main(int argc, char* argv[]) {
    const Model model = make_demo_model();
    const auto width = model.hidden_size();
    // Token 2 starts with the same embedding at positions 0 and 2, but its context differs.
    const std::vector<int> token_ids = {2, 0, 2, 1};
    // Defer lookup until a stage requests it. --forward embeds the IDs itself.
    const auto embeddings = [&] { return model.embed_tokens(token_ids); };
    // Print enough digits for the Python checker to recover each FP32 value exactly.
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (argc == 1) {
        print_rows(embeddings(), width);
        return 0;
    }

    // Layer options inspect layer 0. Model options run the whole stack.
    const DecoderLayer& layer = model.layer(0);
    std::size_t new_tokens = 0;
    struct Command {
        std::string_view option;
        std::function<void()> run;
        bool takes_count = false;
    };
    // argv[1] selects one callback. The layer computes the prerequisites for
    // that stage, so --weights also runs RMSNorm, Q/K projection, RoPE and scoring.
    const Command commands[] = {
        {"--rmsnorm", [&] { print_rows(layer.normalize_for_attention(embeddings()), width); }},
        {"--qkv", [&] {
            const auto qkv = layer.project_qkv(embeddings());
            print_rows(qkv.qk.queries, width);
            print_rows(qkv.qk.keys, width);
            print_rows(qkv.values, width);
        }},
        {"--rope", [&] {
            const auto qk = layer.rotary_query_key(embeddings());
            print_rows(qk.queries, width);
            print_rows(qk.keys, width);
        }},
        // Scores and weights have one column per key token.
        {"--scores", [&] { print_rows(layer.attention_scores(embeddings()), token_ids.size()); }},
        {"--weights", [&] { print_rows(layer.attention_weights(embeddings()), token_ids.size()); }},
        {"--attention", [&] { print_rows(layer.attention_output(embeddings()), width); }},
        {"--o-proj", [&] { print_rows(layer.project_attention_output(embeddings()), width); }},
        {"--residual", [&] { print_rows(layer.attention_residual(embeddings()), width); }},
        {"--post-attention-rmsnorm", [&] { print_rows(layer.normalize_for_ffn(embeddings()), width); }},
        {"--gate", [&] { print_rows(layer.project_gate(embeddings()), model.intermediate_size()); }},
        {"--up", [&] { print_rows(layer.project_up(embeddings()), model.intermediate_size()); }},
        {"--swiglu", [&] { print_rows(layer.swiglu_output(embeddings()), model.intermediate_size()); }},
        {"--ffn", [&] { print_rows(layer.ffn_output(embeddings()), width); }},
        {"--ffn-residual", [&] { print_rows(layer.forward(embeddings()), width); }},
        {"--forward", [&] { print_rows(model.forward(token_ids), width); }},
        {"--final-rmsnorm", [&] { print_rows(model.final_rmsnorm(token_ids), width); }},
        {"--logits", [&] { print_rows(model.logits(token_ids), model.vocab_size()); }},
        {"--next-token", [&] { std::cout << model.greedy_next_token(token_ids) << '\n'; }},
        {"--generate", [&] {
            const auto sequence = model.generate(token_ids, new_tokens);
            for (auto i = token_ids.size(); i < sequence.size(); ++i) {
                if (i != token_ids.size()) {
                    std::cout << ' ';
                }
                std::cout << sequence[i];
            }
            std::cout << '\n';
        }, true},
    };

    for (const auto& command : commands) {
        if (command.option != argv[1] || argc != (command.takes_count ? 3 : 2)) {
            continue;
        }
        if (command.takes_count) {
            const std::string_view count = argv[2];
            const auto end = count.data() + count.size();
            const auto result = std::from_chars(count.data(), end, new_tokens);
            if (result.ec != std::errc{} || result.ptr != end) {
                break;
            }
        }
        command.run();
        return 0;
    }

    // Generate usage from the same table so new options appear automatically.
    std::cerr << "Usage: transformer_inference_engine [";
    const char* separator = "";
    for (const auto& command : commands) {
        std::cerr << separator << command.option;
        if (command.takes_count) {
            std::cerr << " N";
        }
        separator = " | ";
    }
    std::cerr << "]\n";
    return 1;
}
