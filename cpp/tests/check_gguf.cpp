#include "loaders/gguf/gguf.h"
#include "loaders/gguf/quantized.h"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

std::string little_endian(std::uint64_t n, unsigned bytes = 8) {
    std::string result;
    for (unsigned i = 0; i < bytes; ++i) {
        result.push_back(static_cast<char>(n & 255));
        n >>= 8;
    }
    return result;
}

std::string text(const std::string& s) {
    return little_endian(s.size()) + s;
}

auto parse(const std::string& bytes) {
    std::istringstream input(bytes);
    return gguf::read(input);
}

void reject(const std::string& bytes, const char* problem) {
    try {
        parse(bytes);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(std::string("Accepted GGUF with ") + problem);
}

void exercise(unsigned alignment) {
    const bool custom = alignment != 32;
    std::string bytes = "GGUF" + little_endian(3, 4) + little_endian(2) + little_endian(custom ? 3 : 2);
    bytes += text("general.name") + little_endian(8, 4) + text("tiny");
    // ARRAY of two STRINGs, followed by another field or the tensor directory.
    bytes += text("tokenizer.ggml.tokens") + little_endian(9, 4) + little_endian(8, 4);
    bytes += little_endian(2) + text("a") + text("bc");
    if (custom) bytes += text("general.alignment") + little_endian(4, 4) + little_endian(alignment, 4);
    const auto alignment_value = bytes.size() - 4;

    bytes += text("first") + little_endian(2, 4);
    const auto width = bytes.size();
    bytes += little_endian(3) + little_endian(2) + little_endian(0, 4) + little_endian(0);
    bytes += text("other") + little_endian(1, 4) + little_endian(4);
    const auto type = bytes.size();
    bytes += little_endian(1, 4) + little_endian(alignment);
    while (bytes.size() % alignment) bytes.push_back('\0');
    const auto data = bytes.size();
    bytes.resize(data + alignment + 8, '\0');

    const auto file = parse(bytes);
    check(file.version == 3 && file.alignment == alignment && file.data_offset == data, "Wrong GGUF header");
    check(gguf::display(file.metadata.at("general.name")) == "\"tiny\"" && gguf::display(file.metadata.at("tokenizer.ggml.tokens")) == "STRING[2]",
          "Wrong GGUF metadata");
    check(file.tensors.size() == 2, "Wrong tensor count");
    const auto& a = file.tensors[0];
    const auto& b = file.tensors[1];
    check(a.name == "first" && a.type == "F32" && a.dimensions == std::vector<std::uint64_t>{3, 2} &&
          a.offset == 0 && a.size == 24, "Wrong F32 descriptor");
    check(b.name == "other" && b.type == "F16" && b.dimensions == std::vector<std::uint64_t>{4} &&
          b.offset == alignment && b.size == 8, "Wrong F16 descriptor");

    auto replace = [&](std::size_t at, const std::string& value) {
        return std::string(bytes).replace(at, value.size(), value);
    };
    reject(replace(0, "BAD!"), "bad magic");
    reject(replace(4, little_endian(99, 4)), "unknown version");
    reject(replace(width, little_endian(0)), "zero dimension");
    reject(replace(width, little_endian(UINT64_MAX / 2 + 2)), "overflowing shape");
    reject(replace(type, little_endian(999, 4)), "unknown tensor type");
    reject(replace(type + 4, little_endian(0)), "overlapping tensors");
    reject(replace(type + 4, little_endian(alignment / 2)), "misaligned offset");
    reject(replace(type + 4, little_endian(UINT64_MAX - alignment + 1)), "overflowing offset");
    reject(replace(bytes.find("other"), "first"), "duplicate tensor name");
    reject(bytes.substr(0, type + 5), "truncated directory");
    reject(bytes.substr(0, bytes.size() - 1), "truncated tensor");
    if (custom) {
        reject(replace(alignment_value, little_endian(0, 4)), "zero alignment");
        reject(replace(alignment_value, little_endian(4, 4)), "alignment below eight");
    }
}

void check_blocks(unsigned type, unsigned width_per_block, unsigned block_bytes) {
    std::string header = "GGUF" + little_endian(3, 4) + little_endian(1) + little_endian(0);
    header += text("matrix") + little_endian(2, 4);
    auto matrix = [&](unsigned width, unsigned rows) {
        auto bytes = header + little_endian(width) + little_endian(rows) + little_endian(type, 4) + little_endian(0);
        while (bytes.size() % 32) bytes.push_back('\0');
        return bytes + std::string(2 * block_bytes, '\0');
    };
    const auto file = parse(matrix(width_per_block, 2));
    check(file.tensors.at(0).size == 2 * block_bytes, "Wrong quantized block size");
    // Same total elements, but blocks cannot span row boundaries.
    reject(matrix(width_per_block / 2, 4), "partial row block");
}

void check_q8_values() {
    // 0x3800 is FP16 0.5. Exercise both signed endpoints and a short final batch.
    const auto block = little_endian(0x3800, 2) + std::string("\x80\xff\x00\x7f", 4) + std::string(28, 0);
    std::string bytes;
    for (int i = 0; i < 1024; ++i) bytes += block;
    bytes += little_endian(1, 2) + std::string(32, 1); // smallest positive FP16 subnormal
    std::istringstream input(bytes);
    auto w = gguf::read_quantized(input, "Q8_0", bytes.size());
    check(w[0] == -64 && w[1] == -0.5f && w[2] == 0 && w[3] == 63.5f, "Wrong signed Q8_0 values");
    check(w.back() == 0x1p-24f, "Wrong Q8_0 subnormal scale or batch boundary");
    for (const auto& bad : {block.substr(0, 33), little_endian(0x7c00, 2) + std::string(32, 0)}) {
        std::istringstream truncated(bad);
        try {
            gguf::read_quantized(truncated, "Q8_0", 34);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("Accepted invalid Q8_0 block");
    }
}

void check_q4_values() {
    // Low nibbles ascend from 0 to 15 and high nibbles descend from 15 to 0.
    std::string packed;
    for (int j = 0; j < 16; ++j) packed += static_cast<char>(j | ((15 - j) << 4));
    const auto scale = little_endian(0xb800, 2); // -0.5
    const auto minimum = little_endian(0xc000, 2); // -2
    std::istringstream input(scale + packed + scale + minimum + packed);
    const auto centered = gguf::read_quantized(input, "Q4_0", 18);
    const auto affine = gguf::read_quantized(input, "Q4_1", 20);
    for (int j = 0; j < 16; ++j) {
        check(centered[j] == (8 - j) * 0.5f && centered[16 + j] == (j - 7) * 0.5f, "Wrong Q4_0 order");
        check(affine[j] == -2 - j * 0.5f && affine[16 + j] == -2 - (15 - j) * 0.5f, "Wrong Q4_1 offset");
    }
    std::istringstream invalid(scale + little_endian(0x7e00, 2) + packed);
    try {
        gguf::read_quantized(invalid, "Q4_1", 20);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Accepted nonfinite Q4_1 minimum");
}

void check_metadata() {
    const auto header = "GGUF" + little_endian(3, 4) + little_endian(0) + little_endian(1);
    auto field = [&](unsigned type, const std::string& value) {
        auto bytes = header + text("test.value") + little_endian(type, 4) + value;
        while (bytes.size() % 32) bytes.push_back('\0');
        return bytes;
    };
    check(gguf::display(parse(field(4, little_endian(30, 4))).metadata.at("test.value")) == "30", "Wrong UINT32");
    check(gguf::display(parse(field(7, little_endian(1, 1))).metadata.at("test.value")) == "true", "Wrong BOOL");
    const auto floats = little_endian(6, 4) + little_endian(2) + little_endian(0);
    check(gguf::display(parse(field(9, floats)).metadata.at("test.value")) == "FLOAT32[2]", "Wrong array summary");
    reject(field(7, little_endian(2, 1)), "invalid boolean");
    reject(field(8, little_endian(UINT64_MAX)), "oversized string");
    reject(field(9, little_endian(6, 4) + little_endian(UINT64_MAX)), "overflowing array");
    reject(field(99, ""), "unknown metadata type");
}
}

int main() try {
    exercise(32);
    exercise(48);
    exercise(64);
    check_metadata();
    check_q8_values();
    check_q4_values();
    check_blocks(8, 32, 34); // Q8_0
    check_blocks(2, 32, 18); // Q4_0
    check_blocks(3, 32, 20); // Q4_1
    check_blocks(6, 32, 22); // Q5_0
    check_blocks(12, 256, 144); // Q4_K
    check_blocks(13, 256, 176); // Q5_K
    check_blocks(14, 256, 210); // Q6_K
    const auto entry = text("general.name") + little_endian(8, 4) + text("tiny");
    auto duplicate = "GGUF" + little_endian(3, 4) + little_endian(0) + little_endian(2) + entry + entry;
    while (duplicate.size() % 32) duplicate.push_back('\0');
    reject(duplicate, "duplicate metadata key");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
