#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

// Decode an IEEE binary16 bit pattern, including subnormal values.
float from_half(std::uint16_t bits);

// Read count contiguous little-endian F32, F16 or BF16 values at the current stream position.
std::vector<float> read_float_weights(std::istream& input, const std::string& dtype, std::size_t count);
