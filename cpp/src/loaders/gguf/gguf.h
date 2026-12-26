#pragma once

#include <cstdint>
#include <istream>
#include <map>
#include <string>
#include <vector>
#include <variant>

namespace gguf {
struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dimensions; // GGML order, innermost dimension first
    std::string type;
    std::uint64_t offset; // relative to the aligned start of tensor data
    std::uint64_t size;
};

struct ArrayInfo {
    std::string type;
    std::uint64_t count;
};
using Value = std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t,
                           std::uint32_t, std::int32_t, float, bool, std::string, ArrayInfo,
                           std::uint64_t, std::int64_t, double>;
std::string display(const Value& value);

struct Index {
    std::uint32_t version;
    std::uint32_t alignment = 32;
    std::uint64_t data_offset;
    std::map<std::string, Value> metadata;
    std::vector<Tensor> tensors;
};

// Inspect a seekable binary stream without loading the weights.
Index read(std::istream& input);
}
