#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace gguf {
inline constexpr unsigned block_elements = 32;
inline constexpr unsigned q8_bytes = 2 + block_elements;
inline constexpr unsigned q4_0_bytes = 2 + block_elements / 2;
inline constexpr unsigned q4_1_bytes = 4 + block_elements / 2;
inline constexpr unsigned q5_0_bytes = 2 + 4 + block_elements / 2;
inline constexpr unsigned k_block_elements = 256;
inline constexpr unsigned q4_k_bytes = 4 + 12 + k_block_elements / 2;
inline constexpr unsigned q6_k_bytes = k_block_elements / 2 + k_block_elements / 4 + 16 + 2;

struct BlockLayout {
    std::size_t elements, bytes;
    void (*expand)(const unsigned char*, float*);
};
BlockLayout block_layout(const std::string& type);
// Check the floating-point parameters without unpacking the integer weights.
void validate_block(const BlockLayout& layout, const unsigned char* block);

// Expand complete GGML blocks from the current stream position.
std::vector<float> read_quantized(std::istream& input, const std::string& type, std::uint64_t bytes);
}
