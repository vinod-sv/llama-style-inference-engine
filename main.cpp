#include "model.h"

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
    std::vector<DecoderLayerWeights> layers(1);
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
    return Model(config, std::move(embedding_weights), std::move(layers));
}

void print_rows(const std::vector<float>& rows, std::size_t width) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i] << ((i + 1) % width == 0 ? '\n' : ' ');
    }
}

int main(int argc, char* argv[]) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "--rmsnorm" && mode != "--qkv" &&
                     mode != "--rope" && mode != "--scores" && mode != "--weights" &&
                     mode != "--attention" && mode != "--o-proj" && mode != "--residual")) {
        std::cerr << "Usage: transformer_inference_engine [--rmsnorm | --qkv | --rope | --scores | "
                     "--weights | --attention | --o-proj | --residual]\n";
        return 1;
    }
    const Model model = make_demo_model();
    const auto hidden_size = model.hidden_size();
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto embeddings = model.embed_tokens(token_ids);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (mode.empty()) {
        print_rows(embeddings, hidden_size);
        return 0;
    }
    // The first decoder layer takes the prompt embeddings as its hidden rows.
    constexpr std::size_t layer = 0;
    if (mode == "--rmsnorm") {
        print_rows(model.normalize_for_attention(embeddings, layer), hidden_size);
        return 0;
    }
    if (mode == "--qkv") {
        const auto projections = model.project_qkv(embeddings, layer);
        print_rows(projections.qk.queries, hidden_size);
        print_rows(projections.qk.keys, hidden_size);
        print_rows(projections.values, hidden_size);
        return 0;
    }
    if (mode == "--rope") {
        const auto qk = model.rotary_query_key(embeddings, layer);
        print_rows(qk.queries, hidden_size);
        print_rows(qk.keys, hidden_size);
        return 0;
    }
    if (mode == "--residual") {
        print_rows(model.attention_residual(embeddings, layer), hidden_size);
        return 0;
    }
    if (mode == "--o-proj") {
        print_rows(model.project_attention_output(embeddings, layer), hidden_size);
        return 0;
    }
    if (mode == "--attention") {
        print_rows(model.attention_output(embeddings, layer), hidden_size);
        return 0;
    }
    if (mode == "--weights") {
        print_rows(model.attention_weights(embeddings, layer), token_ids.size());
        return 0;
    }
    print_rows(model.attention_scores(embeddings, layer), token_ids.size());
}
