#include "ops/embedding.h"

#include <stdexcept>

// Both matrices store one row after another in a flat vector.
// Input table: [vocab_size, hidden_size]. Output: [token_count, hidden_size].
std::vector<float> lookup_embeddings(const std::vector<float>& table,
                                     std::size_t hidden_size,
                                     const std::vector<int>& token_ids) {
    std::vector<float> output;
    lookup_embeddings(table, hidden_size, token_ids, output);
    return output;
}

void lookup_embeddings(const std::vector<float>& table, std::size_t hidden_size,
                       const std::vector<int>& token_ids, std::vector<float>& output) {
    if (&output == &table) {
        throw std::invalid_argument("Embedding output must be separate from the table");
    }
    if (hidden_size == 0 || table.size() % hidden_size != 0) {
        throw std::invalid_argument("The embedding table must contain whole rows");
    }
    const std::size_t vocab_size = table.size() / hidden_size;
    if (token_ids.size() > output.max_size() / hidden_size) {
        throw std::length_error("The embedding output is too large");
    }
    output.clear();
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
}
