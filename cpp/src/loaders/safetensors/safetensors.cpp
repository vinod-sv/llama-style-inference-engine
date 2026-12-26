#include "loaders/safetensors/safetensors.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace {
using Json = nlohmann::json;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error("SafeTensors: " + message);
}

std::uint64_t as_uint(const Json& value) {
    require(value.is_number_unsigned(), "expected unsigned dimension or byte offset");
    return value.get<std::uint64_t>();
}

Json parse_header(const std::string& header) {
    require(header.front() == '{' && header.find('\0') == std::string::npos, "invalid JSON header");
    // The JSON library would otherwise silently keep the last occurrence of each key.
    std::vector<std::set<std::string>> keys;
    return Json::parse(header, [&](int depth, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        require(depth <= 3, "unexpected nested data");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key) {
            const auto& key = value.get_ref<const std::string&>();
            require(keys.back().insert(key).second, "duplicate key " + key);
        }
        return true;
    });
}

float from_bits(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float from_half(std::uint32_t bits) {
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
}  // namespace

SafeTensors::SafeTensors(const std::string& path) : input_(path, std::ios::binary | std::ios::ate) {
    require(input_.is_open(), "cannot open " + path);
    const std::streamoff length = input_.tellg();
    require(length >= 8, "missing header length");
    input_.seekg(0);
    unsigned char prefix[8];
    require(bool(input_.read(reinterpret_cast<char*>(prefix), 8)), "truncated header length");
    std::uint64_t size = 0;
    for (int i = 0; i < 8; ++i) size |= std::uint64_t(prefix[i]) << (8 * i);
    require(size && size <= 100000000 && size <= std::uint64_t(length - 8), "invalid header length");
    std::string header(static_cast<std::size_t>(size), ' ');
    require(bool(input_.read(header.data(), header.size())), "truncated header");
    const auto root = parse_header(header);
    const auto data_start = static_cast<std::streamoff>(8 + size);
    const auto data_size = static_cast<std::uint64_t>(length - data_start);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto& [name, entry] : root.items()) {
        require(entry.is_object(), "invalid entry " + name);
        if (name == "__metadata__") {
            for (const auto& value : entry) require(value.is_string(), "invalid metadata");
            continue;
        }
        const auto dtype = entry.at("dtype").get<std::string>();
        require(dtype == "F32" || dtype == "BF16" || dtype == "F16", "unsupported dtype for " + name);
        const auto& offsets = entry.at("data_offsets");
        require(offsets.is_array() && offsets.size() == 2, "invalid offsets for " + name);
        const auto begin = as_uint(offsets[0]), end = as_uint(offsets[1]);
        require(begin <= end && end <= data_size, "out-of-bounds tensor " + name);
        ranges.emplace_back(begin, end);
        Tensor tensor{dtype, {}, data_start + static_cast<std::streamoff>(begin), 1};
        require(entry.at("shape").is_array(), "invalid shape for " + name);
        for (const auto& dim : entry.at("shape")) {
            const auto n = as_uint(dim);
            require(n <= std::numeric_limits<std::size_t>::max() &&
                    (!n || tensor.count <= std::vector<float>().max_size() / n), "shape overflow for " + name);
            tensor.shape.push_back(static_cast<std::size_t>(n));
            tensor.count *= static_cast<std::size_t>(n);
        }
        require(end - begin == tensor.count * (dtype == "F32" ? 4u : 2u), "byte count mismatch for " + name);
        tensors_.emplace(name, std::move(tensor));
    }
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t cursor = 0;
    for (const auto& [begin, end] : ranges) {
        require(begin == cursor, "gap or overlap in tensor data");
        cursor = end;
    }
    require(cursor == data_size, "unindexed trailing data");
}

bool SafeTensors::contains(const std::string& name) const {
    return tensors_.count(name) != 0;
}

std::vector<float> SafeTensors::take(const std::string& name, const std::vector<std::size_t>& shape) {
    const auto it = tensors_.find(name);
    require(it != tensors_.end(), "missing tensor " + name);
    const auto& tensor = it->second;
    require(tensor.shape == shape, "unexpected shape for " + name);
    input_.seekg(tensor.position);
    std::vector<float> result(tensor.count);
    const bool bf16 = tensor.dtype == "BF16";
    const std::size_t stride = tensor.dtype == "F32" ? 4 : 2;
    unsigned char buffer[32768];
    for (std::size_t i = 0; i < result.size();) {
        const auto count = std::min(result.size() - i, sizeof(buffer) / stride);
        require(bool(input_.read(reinterpret_cast<char*>(buffer), count * stride)), "cannot read " + name);
        for (std::size_t j = 0; j < count; ++j) {
            const auto* p = buffer + j * stride;
            const std::uint32_t low = p[0] | (p[1] << 8);
            if (stride == 4) result[i++] = from_bits(low | (p[2] << 16) | (std::uint32_t(p[3]) << 24));
            else result[i++] = bf16 ? from_bits(low << 16) : from_half(low);
        }
    }
    tensors_.erase(it);
    return result;
}

void SafeTensors::require_empty() const {
    if (!tensors_.empty()) throw std::runtime_error("SafeTensors: unexpected tensor " + tensors_.begin()->first);
}
