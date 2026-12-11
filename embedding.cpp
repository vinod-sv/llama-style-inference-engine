#include <cstddef>
#include <iostream>
#include <stdexcept>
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

int main() {
    constexpr std::size_t hidden_size = 3;
    const std::vector<float> table = {
         0.5f, -1.0f,  2.0f,  // token 0
        -0.5f,  1.5f,  0.0f,  // token 1
         3.0f,  0.0f, -2.5f,  // token 2
    };
    const std::vector<int> token_ids = {2, 0, 2, 1};
    const auto output = lookup_embeddings(table, hidden_size, token_ids);
    for (std::size_t position = 0; position < token_ids.size(); ++position) {
        for (std::size_t column = 0; column < hidden_size; ++column) {
            std::cout << output[position * hidden_size + column]
                      << (column + 1 == hidden_size ? '\n' : ' ');
        }
    }
}
