#include "loaders/gguf/quantized.h"
#include "loaders/float_weights.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gguf {
namespace {
float parameter(const unsigned char* p) {
    const float value = from_half(p[0] | (p[1] << 8));
    if (!std::isfinite(value)) throw std::runtime_error("GGUF: nonfinite block parameter");
    return value;
}

void expand_q8(const unsigned char* block, float* out) {
    const float scale = parameter(block);
    for (unsigned j = 0; j < block_elements; ++j) {
        const int byte = block[2 + j];
        out[j] = scale * (byte < 128 ? byte : byte - 256);
    }
}

template<bool has_minimum>
void expand_q4(const unsigned char* block, float* out) {
    const float scale = parameter(block);
    const float minimum = has_minimum ? parameter(block + 2) : 0.0f;
    const auto* packed = block + (has_minimum ? 4 : 2);
    // Q4_0 centers each unsigned nibble at 8. Q4_1 uses an explicit FP16
    // minimum instead. The halves of the row block share the same 16 bytes.
    const int zero = has_minimum ? 0 : 8;
    for (unsigned j = 0; j < block_elements / 2; ++j) {
        const int low = packed[j] & 15;
        const int high = packed[j] >> 4;
        out[j] = scale * (low - zero) + minimum;
        out[j + block_elements / 2] = scale * (high - zero) + minimum;
    }
}

void expand_q5_0(const unsigned char* block, float* out) {
    const float scale = parameter(block);
    const auto* high_bits = block + 2;
    const auto* packed = high_bits + 4;
    // Bit i of the mask supplies the fifth bit for weight i. Decode both
    // halves together so each packed byte is read only once.
    unsigned first = high_bits[0] | (high_bits[1] << 8);
    unsigned second = high_bits[2] | (high_bits[3] << 8);
    for (unsigned i = 0; i < block_elements / 2; ++i) {
        const int lo = (packed[i] & 15) | ((first & 1) << 4);
        const int hi = (packed[i] >> 4) | ((second & 1) << 4);
        out[i] = scale * (lo - 16);
        out[i + 16] = scale * (hi - 16);
        first >>= 1;
        second >>= 1;
    }
}

void expand_q4_k(const unsigned char* block, float* out) {
    const float scale = parameter(block);
    const float minimum = parameter(block + 2);
    const auto* params = block + 4;
    const auto* packed = params + 12;
    // Eight groups each have a 6-bit scale and minimum. Groups 4..7 take
    // their upper two bits from the unused bits of groups 0..3.
    for (unsigned group = 0; group < 8; ++group) {
        const unsigned j = group % 4;
        const int s = group < 4 ? params[j] & 63 : (params[8 + j] & 15) | ((params[j] >> 6) << 4);
        const int m = group < 4 ? params[j + 4] & 63 : (params[8 + j] >> 4) | ((params[j + 4] >> 6) << 4);
        const float step = scale * s;
        const float offset = minimum * m;
        const auto* pair = packed + 32 * (group / 2);
        const auto shift = 4 * (group % 2);
        for (unsigned i = 0; i < 32; ++i)
            out[group * 32 + i] = step * ((pair[i] >> shift) & 15) - offset;
    }
}

void expand_q6_k(const unsigned char* block, float* out) {
    const auto* high_bits = block + 128;
    const auto* scales = high_bits + 64;
    const float scale = parameter(scales + 16);
    // Each 128-weight half has four lanes of 32. Lanes 0 and 2 store
    // their low four bits in opposite nibbles of one byte, as do 1 and 3.
    // Each high byte supplies two bits to each of the four lanes.
    for (unsigned group = 0; group < 16; ++group) {
        const int byte = scales[group];
        const float step = scale * (byte < 128 ? byte : byte - 256);
        const unsigned half = group / 8, lane = (group / 2) % 4;
        const unsigned start = (group % 2) * 16;
        const auto* low = block + half * 64 + (lane % 2) * 32 + start;
        const auto* high = high_bits + half * 32 + start;
        for (unsigned i = 0; i < 16; ++i) {
            const int lo = (low[i] >> (4 * (lane / 2))) & 15;
            const int hi = (high[i] >> (2 * lane)) & 3;
            out[group * 16 + i] = step * (16 * hi + lo - 32);
        }
    }
}
}

BlockLayout block_layout(const std::string& type) {
    if (type == "Q8_0") return {block_elements, q8_bytes, expand_q8};
    if (type == "Q4_0") return {block_elements, q4_0_bytes, expand_q4<false>};
    if (type == "Q4_1") return {block_elements, q4_1_bytes, expand_q4<true>};
    if (type == "Q5_0") return {block_elements, q5_0_bytes, expand_q5_0};
    if (type == "Q4_K") return {k_block_elements, q4_k_bytes, expand_q4_k};
    if (type == "Q6_K") return {k_block_elements, q6_k_bytes, expand_q6_k};
    throw std::runtime_error("GGUF: unsupported type " + type);
}

void validate_block(const BlockLayout& layout, const unsigned char* block) {
    // Only Q6_K places its FP16 scale at the end of the block.
    parameter(layout.expand == expand_q6_k ? block + q6_k_bytes - 2 : block);
    if (layout.expand == expand_q4<true> || layout.expand == expand_q4_k) parameter(block + 2);
}

std::vector<float> read_quantized(std::istream& input, const std::string& type, std::uint64_t bytes) {
    const auto layout = block_layout(type);
    const auto stride = layout.bytes;
    if (bytes % stride) throw std::runtime_error("GGUF: incomplete " + type + " block");
    if (bytes / stride > std::vector<float>().max_size() / layout.elements)
        throw std::runtime_error("GGUF: tensor too large");
    const auto count = static_cast<std::size_t>(bytes / stride);
    std::vector<float> weights(count * layout.elements);
    // Batch reads without keeping a second copy of the full tensor.
    unsigned char buffer[32768];
    const std::size_t batch = sizeof(buffer) / stride;
    for (std::size_t i = 0; i < count;) {
        const auto blocks = std::min(batch, count - i);
        if (!input.read(reinterpret_cast<char*>(buffer), blocks * stride))
            throw std::runtime_error("GGUF: truncated " + type + " tensor");
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* block = buffer + b * stride;
            auto* out = weights.data() + (i + b) * layout.elements;
            layout.expand(block, out);
        }
        i += blocks;
    }
    return weights;
}
}
