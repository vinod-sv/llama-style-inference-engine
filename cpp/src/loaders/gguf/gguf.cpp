#include "loaders/gguf/gguf.h"
#include "loaders/gguf/quantized.h"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gguf {
namespace {
using namespace std;

void require(bool ok, const string& message) {
    if (!ok) throw runtime_error("GGUF: " + message);
}

uint64_t product(uint64_t a, uint64_t b) {
    require(!b || a <= numeric_limits<uint64_t>::max() / b, "size overflow");
    return a * b;
}

class Reader {
    istream& input;
public:
    uint64_t remaining;

    explicit Reader(istream& stream) : input(stream) {
        input.seekg(0, ios::end);
        const streamoff size = input.tellg();
        input.seekg(0);
        require(size >= 0 && input.good(), "cannot determine file size");
        remaining = size;
    }

    void bytes(char* dest, uint64_t count) {
        require(count <= remaining && input.read(dest, count), "truncated file");
        remaining -= count;
    }

    template<class T> T number() {
        T value;
        bytes(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }

    string text(uint64_t limit) {
        const auto n = number<uint64_t>();
        require(n <= remaining && n <= limit, "invalid string length");
        string value(n, '\0');
        bytes(value.data(), n);
        return value;
    }

    void skip(uint64_t count) {
        require(count <= remaining, "truncated array");
        // Keep short vocabulary strings in the stream buffer instead of seeking per token.
        if (count < 4096) input.ignore(count);
        else input.seekg(count, ios::cur);
        require(input.good(), "truncated array");
        remaining -= count;
    }
};

bool valid_name(const string& name) {
    return !name.empty() && none_of(name.begin(), name.end(), [](unsigned char c) {
        return c < 32 || c == 127;
    });
}

// GGUF metadata type IDs are distinct from the GGML tensor type IDs below.
enum ValueType : uint32_t {
    U8, I8, U16, I16, U32, I32, F32, Bool, String, Array, U64, I64, F64
};

ArrayInfo array_summary(Reader& r, unsigned depth) {
    require(depth < 16, "array nesting too deep");
    const auto type = r.number<uint32_t>();
    const auto count = r.number<uint64_t>();
    constexpr const char* names[] = {"UINT8","INT8","UINT16","INT16","UINT32","INT32",
        "FLOAT32","BOOL","STRING","ARRAY","UINT64","INT64","FLOAT64"};
    constexpr unsigned widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    require(type <= F64, "unknown array type");
    if (type == String) {
        for (uint64_t i = 0; i < count; ++i) r.skip(r.number<uint64_t>());
    } else if (type == Array) {
        for (uint64_t i = 0; i < count; ++i) array_summary(r, depth + 1);
    } else if (type == Bool) {
        for (uint64_t i = 0; i < count; ++i) require(r.number<uint8_t>() <= 1, "invalid boolean");
    } else {
        r.skip(product(count, widths[type]));
    }
    return {names[type], count};
}

Value read_value(Reader& r, uint32_t type) {
    switch (type) {
        case U8:  return r.number<uint8_t>();
        case I8:  return r.number<int8_t>();
        case U16: return r.number<uint16_t>();
        case I16: return r.number<int16_t>();
        case U32: return r.number<uint32_t>();
        case I32: return r.number<int32_t>();
        case U64: return r.number<uint64_t>();
        case I64: return r.number<int64_t>();
        case F32: return r.number<float>();
        case F64: return r.number<double>();
        case Bool: {
            const auto value = r.number<uint8_t>();
            require(value <= 1, "invalid boolean");
            return value != 0;
        }
        case String: return r.text(16 * 1024 * 1024);
        case Array: return array_summary(r, 0);
        default: throw runtime_error("GGUF: unknown metadata type " + to_string(type));
    }
}

struct Layout {
    const char* name;
    unsigned elements, bytes;
};

Layout layout(uint32_t type) {
    // Block bytes include scales and any other per-block metadata.
    switch (type) {
        case 0:  return {"F32", 1, 4};
        case 1:  return {"F16", 1, 2};
        case 2:  return {"Q4_0", block_elements, q4_0_bytes};
        case 3:  return {"Q4_1", block_elements, q4_1_bytes};
        case 6:  return {"Q5_0", block_elements, q5_0_bytes};
        case 8:  return {"Q8_0", block_elements, q8_bytes};
        case 12: return {"Q4_K", k_block_elements, q4_k_bytes};
        case 13: return {"Q5_K", 256, 176};
        case 14: return {"Q6_K", k_block_elements, q6_k_bytes};
        case 30: return {"BF16", 1, 2};
        default: throw runtime_error("GGUF: unsupported tensor type " + to_string(type));
    }
}
}

string display(const Value& value) {
    return visit([](const auto& v) {
        using T = decay_t<decltype(v)>;
        ostringstream out;
        if constexpr (is_same_v<T, string>) {
            out << '"';
            for (unsigned char c : v) {
                if (c < 32 || c == 127) {
                    out << "\\x" << hex << setw(2) << setfill('0') << unsigned(c);
                } else {
                    if (c == '"' || c == '\\') out << '\\';
                    out << c;
                }
            }
            out << '"';
        } else if constexpr (is_same_v<T, ArrayInfo>) {
            out << v.type << "[" << v.count << "]";
        } else if constexpr (is_same_v<T, bool>) {
            out << boolalpha << v;
        } else {
            // Unary plus prints byte-sized integers as numbers.
            out << setprecision(numeric_limits<T>::max_digits10) << +v;
        }
        return out.str();
    }, value);
}

Index read(std::istream& input) {
    Reader r(input);
    const auto length = r.remaining;
    const uint16_t one = 1;
    require(*reinterpret_cast<const unsigned char*>(&one) == 1, "requires a little-endian host");
    require(r.number<uint32_t>() == 0x46554747, "invalid magic");
    Index index;
    index.version = r.number<uint32_t>();
    require(index.version == 3, "expected little-endian GGUF v3");
    const auto tensors = r.number<uint64_t>();
    const auto entries = r.number<uint64_t>();
    for (uint64_t i = 0; i < entries; ++i) {
        auto key = r.text(65535);
        require(valid_name(key), "invalid metadata key");
        const auto type = r.number<uint32_t>();
        auto value = read_value(r, type);
        if (key == "general.alignment") {
            require(type == U32, "expected UINT32 alignment");
            index.alignment = get<uint32_t>(value);
            require(index.alignment && index.alignment % 8 == 0, "invalid alignment");
        }
        require(index.metadata.emplace(key, std::move(value)).second, "duplicate key " + key);
    }

    set<string> names;
    for (uint64_t i = 0; i < tensors; ++i) {
        Tensor t;
        t.name = r.text(64);
        require(valid_name(t.name) && names.insert(t.name).second, "invalid or duplicate tensor name");
        const auto rank = r.number<uint32_t>();
        require(rank >= 1 && rank <= 4, "invalid rank for " + t.name);
        for (uint32_t d = 0; d < rank; ++d) {
            t.dimensions.push_back(r.number<uint64_t>());
            require(t.dimensions.back() != 0, "zero dimension for " + t.name);
        }
        const auto block = layout(r.number<uint32_t>());
        t.type = block.name;
        // Each row must contain whole blocks, even if the total element count divides evenly.
        require(t.dimensions.front() % block.elements == 0, "partial block in " + t.name);
        t.size = product(t.dimensions.front() / block.elements, block.bytes);
        for (size_t d = 1; d < rank; ++d) t.size = product(t.size, t.dimensions[d]);
        t.offset = r.number<uint64_t>();
        require(t.offset % index.alignment == 0, "misaligned tensor " + t.name);
        index.tensors.push_back(std::move(t));
    }

    const auto end = length - r.remaining;
    const auto padding = (index.alignment - end % index.alignment) % index.alignment;
    require(padding <= r.remaining, "missing data alignment padding");
    index.data_offset = end + padding;
    const auto available = length - index.data_offset;
    vector<pair<uint64_t, uint64_t>> ranges;
    for (const auto& t : index.tensors) {
        require(t.offset <= available && t.size <= available - t.offset, "out of bounds: " + t.name);
        ranges.emplace_back(t.offset, t.offset + t.size);
    }
    sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        require(ranges[i - 1].second <= ranges[i].first, "overlapping tensors");
    return index;
}
}
