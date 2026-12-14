#include "attention.h"
#include "embedding.h"
#include "linear.h"
#include "model.h"
#include "rmsnorm.h"
#include "rope.h"

#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

Model make_demo_model() {
    Model model;
    model.config = {3, 4};  // Three tokens, one head with two rotary pairs.
    model.embed_tokens = {
         0.5f, -1.0f,  2.0f,  1.0f,  // token 0
        -0.5f,  1.5f,  0.0f, -1.0f,  // token 1
         3.0f,  0.0f, -2.5f,  0.5f,  // token 2
    };
    model.layers.emplace_back();
    auto& layer = model.layers.back();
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
    return model;
}

void print_rows(const std::vector<float>& rows, std::size_t width) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i] << ((i + 1) % width == 0 ? '\n' : ' ');
    }
}

int main(int argc, char* argv[]) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "--rmsnorm" && mode != "--qkv" &&
                     mode != "--rope" && mode != "--scores")) {
        std::cerr << "Usage: embedding_demo [--rmsnorm | --qkv | --rope | --scores]\n";
        return 1;
    }
    const Model model = make_demo_model();
    model.validate();
    const auto hidden_size = model.config.hidden_size;
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto embeddings = lookup_embeddings(model.embed_tokens, hidden_size, token_ids);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (mode.empty()) {
        print_rows(embeddings, hidden_size);
        return 0;
    }
    const auto& layer = model.layers.front();
    const auto x = rmsnorm(embeddings, layer.pre_attention_rmsnorm_scale, model.config.rms_norm_eps);
    if (mode == "--rmsnorm") {
        print_rows(x, hidden_size);
        return 0;
    }
    auto queries = linear(x, layer.q_proj, hidden_size);
    auto keys = linear(x, layer.k_proj, hidden_size);
    if (mode == "--qkv") {
        print_rows(queries, hidden_size);
        print_rows(keys, hidden_size);
        print_rows(linear(x, layer.v_proj, hidden_size), hidden_size);
        return 0;
    }
    apply_rope(queries, keys, hidden_size, model.config.rope_theta);
    if (mode == "--rope") {
        print_rows(queries, hidden_size);
        print_rows(keys, hidden_size);
        return 0;
    }
    print_rows(causal_attention_scores(queries, keys, hidden_size), token_ids.size());
}
