#include "model.h"

#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <utility>

Model make_demo_model() {
    ModelConfig config{3, 4};  // Three vocabulary entries, one head with two rotary pairs.
    std::vector<float> embedding_weights = {
         0.5f, -1.0f,  2.0f,  1.0f,  // token 0
        -0.5f,  1.5f,  0.0f, -1.0f,  // token 1
         3.0f,  0.0f, -2.5f,  0.5f,  // token 2
    };
    std::vector<DecoderLayerWeights> layers(2);
    auto& layer = layers.front();
    layer.pre_attention_rmsnorm_scale = {1.0f, 0.5f, 1.5f, 1.0f};
    // Distinct toy weights make each projection easy to check by hand.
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
    // A different output projection makes the layer order observable.
    layers[1] = layer;
    for (float& weight : layers[1].o_proj) {
        weight = -weight;
    }
    return Model(config, std::move(embedding_weights), std::move(layers));
}

void print_rows(const std::vector<float>& rows, std::size_t width) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i] << ((i + 1) % width == 0 ? '\n' : ' ');
    }
}

int main(int argc, char* argv[]) {
    const Model model = make_demo_model();
    const auto width = model.hidden_size();
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto embeddings = [&] { return model.embed_tokens(token_ids); };
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (argc == 1) {
        print_rows(embeddings(), width);
        return 0;
    }

    // The first decoder layer takes the prompt embeddings as its hidden rows.
    const DecoderLayer& layer = model.layer(0);
    struct Command {
        std::string_view option;
        std::function<void()> run;
    };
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
        {"--scores", [&] { print_rows(layer.attention_scores(embeddings()), token_ids.size()); }},
        {"--weights", [&] { print_rows(layer.attention_weights(embeddings()), token_ids.size()); }},
        {"--attention", [&] { print_rows(layer.attention_output(embeddings()), width); }},
        {"--o-proj", [&] { print_rows(layer.project_attention_output(embeddings()), width); }},
        {"--residual", [&] { print_rows(layer.attention_residual(embeddings()), width); }},
        {"--forward", [&] { print_rows(model.forward(token_ids), width); }},
    };

    if (argc == 2) {
        for (const auto& command : commands) {
            if (command.option == argv[1]) {
                command.run();
                return 0;
            }
        }
    }

    std::cerr << "Usage: transformer_inference_engine [";
    const char* separator = "";
    for (const auto& command : commands) {
        std::cerr << separator << command.option;
        separator = " | ";
    }
    std::cerr << "]\n";
    return 1;
}
