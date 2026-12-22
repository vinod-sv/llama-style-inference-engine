#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// SmolLM2's byte-level BPE. Special markers are recognized literally.
// No BOS or EOS is inserted automatically by this checkpoint's tokenizer.
class Tokenizer {
public:
    explicit Tokenizer(const std::string& path);
    std::size_t vocab_size() const { return bytes_.size(); }
    std::vector<int> encode(std::string_view text) const;
    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const;

private:
    void encode_piece(std::string_view piece, std::vector<int>& ids) const;

    struct Merge {
        std::size_t rank;
        int id;
    };
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<int, 256> byte_ids_;
    std::vector<std::string> bytes_;
    std::vector<bool> special_;
    std::vector<int> markers_;
};
