#include "loaders/float_weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

float from_bits(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

float from_half(std::uint16_t bits) {
    const auto sign = (bits & 0x8000u) << 16;
    const auto exponent = (bits >> 10) & 31u;
    const auto fraction = bits & 1023u;
    // Subnormals have no implicit leading 1 and use a scale of 2^(-14-10).
    if (!exponent) {
        const float value = std::ldexp(static_cast<float>(fraction), -24);
        return sign ? -value : value;
    }
    // Re-bias normal exponents from 15 to 127. Preserve infinities and NaNs.
    const auto e = exponent == 31 ? 255u : exponent + 112u;
    return from_bits(sign | (e << 23) | (fraction << 13));
}

std::vector<float> read_float_weights(std::istream& input, const std::string& dtype, std::size_t count) {
    if (dtype != "F32" && dtype != "BF16" && dtype != "F16")
        throw std::runtime_error("Unsupported weight type " + dtype);
    std::vector<float> result(count);
    const bool bf16 = dtype == "BF16";
    const std::size_t stride = dtype == "F32" ? 4 : 2;
    unsigned char buffer[32768];
    for (std::size_t i = 0; i < result.size();) {
        const auto chunk = std::min(result.size() - i, sizeof(buffer) / stride);
        if (!input.read(reinterpret_cast<char*>(buffer), chunk * stride))
            throw std::runtime_error("Cannot read " + dtype + " weights");
        for (std::size_t j = 0; j < chunk; ++j) {
            const auto* p = buffer + j * stride;
            const std::uint16_t low = p[0] | (p[1] << 8);
            if (stride == 4) result[i++] = from_bits(low | (p[2] << 16) | (std::uint32_t(p[3]) << 24));
            else result[i++] = bf16 ? from_bits(std::uint32_t(low) << 16) : from_half(low);
        }
    }
    return result;
}
