#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual std::size_t vocab_size() const = 0;
    virtual std::vector<int> encode(std::string_view text) const = 0;
    virtual std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const = 0;
};
