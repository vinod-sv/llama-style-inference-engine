#pragma once

#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

#include <array>
#include <cstdint>
#include <unordered_map>

// SmolLM2's byte-level BPE. Special markers are recognized literally.
// No BOS or EOS is inserted automatically by this checkpoint's tokenizer.
class SmolLM2Tokenizer final : public Tokenizer {
public:
    explicit SmolLM2Tokenizer(const std::string& path);
    std::size_t vocab_size() const override { return bytes_.size(); }
    std::vector<int> encode(std::string_view text) const override;
    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const override;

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

class SmolLM2ChatTemplate final : public ChatTemplate {
public:
    explicit SmolLM2ChatTemplate(const std::string& tokenizer_config);
    std::string render(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const override;
};
