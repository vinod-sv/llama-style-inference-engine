#include "embedding.h"
#include "model.h"
#include "rmsnorm.h"

#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

Model make_demo_model() {
    Model model;
    model.config = {3, 3};  // Vocabulary size and hidden size.
    model.embed_tokens = {
         0.5f, -1.0f,  2.0f,  // token 0
        -0.5f,  1.5f,  0.0f,  // token 1
         3.0f,  0.0f, -2.5f,  // token 2
    };
    model.layers.push_back(DecoderLayerWeights{{1.0f, 0.5f, 1.5f}});
    return model;
}

int main(int argc, char* argv[]) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--rmsnorm")) {
        std::cerr << "Usage: embedding_demo [--rmsnorm]\n";
        return 1;
    }
    const Model model = make_demo_model();
    model.validate();
    const auto hidden_size = model.config.hidden_size;
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto embeddings = lookup_embeddings(model.embed_tokens, hidden_size, token_ids);
    std::vector<float> attention_input;
    if (argc == 2) {
        // Use the first decoder layer for this pre-attention example.
        attention_input = rmsnorm(embeddings, model.layers.front().input_layernorm, model.config.rms_norm_eps);
    }
    const auto& output = argc == 2 ? attention_input : embeddings;
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::size_t position = 0; position < token_ids.size(); ++position) {
        for (std::size_t column = 0; column < hidden_size; ++column) {
            std::cout << output[position * hidden_size + column]
                      << (column + 1 == hidden_size ? '\n' : ' ');
        }
    }
}
