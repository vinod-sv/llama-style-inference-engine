#include "rmsnorm.h"

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

// Both matrices store one row after another in a flat vector.
// Input table: [vocab_size, hidden_size]. Output: [token_count, hidden_size].
std::vector<float> lookup_embeddings(const std::vector<float>& table,
                                     std::size_t hidden_size,
                                     const std::vector<int>& token_ids) {
    if (hidden_size == 0 || table.size() % hidden_size != 0) {
        throw std::invalid_argument("The embedding table must contain whole rows");
    }
    const std::size_t vocab_size = table.size() / hidden_size;
    std::vector<float> output;
    if (token_ids.size() > output.max_size() / hidden_size) {
        throw std::length_error("The embedding output is too large");
    }
    output.reserve(token_ids.size() * hidden_size);

    for (int id : token_ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_size) {
            throw std::out_of_range("Token ID is outside the embedding table");
        }
        // The ID selects the source row. Prompt order sets the output row order.
        const std::size_t row_start = static_cast<std::size_t>(id) * hidden_size;
        for (std::size_t column = 0; column < hidden_size; ++column) {
            output.push_back(table[row_start + column]);
        }
    }
    return output;
}

int main(int argc, char* argv[]) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--rmsnorm")) {
        std::cerr << "Usage: embedding_demo [--rmsnorm]\n";
        return 1;
    }
    constexpr std::size_t hidden_size = 3;
    const std::vector<float> table = {
         0.5f, -1.0f,  2.0f,  // token 0
        -0.5f,  1.5f,  0.0f,  // token 1
         3.0f,  0.0f, -2.5f,  // token 2
    };
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto embeddings = lookup_embeddings(table, hidden_size, token_ids);
    std::vector<float> attention_input;
    if (argc == 2) {
        // Fixed weights stand in for the three learned scales in this layer.
        attention_input = rmsnorm(embeddings, {1.0f, 0.5f, 1.5f}, 1e-5f);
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
