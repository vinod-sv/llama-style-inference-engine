#include "tokenizer/smollm2.h"
#include "tokenizer/tokenizer_unicode.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <functional>

namespace {
using Json = nlohmann::json;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

void check_pipeline(const Json& root) {
    const auto& pre = root.at("pre_tokenizer");
    const auto& stages = pre.at("pretokenizers");
    require(root.at("normalizer").is_null() && root.at("post_processor").is_null() &&
            root.at("padding").is_null() && root.at("truncation").is_null() &&
            root.at("decoder").at("type") == "ByteLevel" && pre.at("type") == "Sequence" &&
            stages.is_array() && stages.size() == 2 &&
            stages[0].at("type") == "Digits" && stages[0].at("individual_digits") == true &&
            stages[1].at("type") == "ByteLevel" && stages[1].at("add_prefix_space") == false &&
            stages[1].at("use_regex") == true, "Expected the SmolLM2 Digits and ByteLevel pipeline");
    const auto& model = root.at("model");
    require(model.at("type") == "BPE" && model.at("dropout").is_null() &&
            model.at("unk_token").is_null() && model.at("continuing_subword_prefix").is_null() &&
            model.at("end_of_word_suffix").is_null() && model.at("byte_fallback") == false &&
            model.at("ignore_merges") == false, "Unsupported BPE configuration");
}

std::uint64_t pair_key(int left, int right) {
    return (std::uint64_t(left) << 32) | std::uint32_t(right);
}
}

SmolLM2Tokenizer::SmolLM2Tokenizer(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open tokenizer " + path);
    const auto root = Json::parse(input);
    check_pipeline(root);
    const auto& model = root.at("model");
    const auto& vocab = model.at("vocab");
    require(vocab.is_object() && vocab.size() <= std::numeric_limits<int>::max(), "Invalid vocabulary");
    bytes_.resize(vocab.size());
    special_.resize(vocab.size());
    std::vector<bool> seen(vocab.size());
    for (const auto& [token, id] : vocab.items()) {
        require(!token.empty() && id.is_number_unsigned() && id < vocab.size(), "Invalid vocabulary ID");
        const int index = id.get<int>();
        require(!seen[index], "Duplicate vocabulary ID");
        seen[index] = true;
    }
    const auto lookup = [&](const std::string& token) { return vocab.at(token).get<int>(); };
    require(root.at("added_tokens").is_array(), "Invalid added tokens");
    for (const auto& entry : root.at("added_tokens")) {
        const auto text = entry.at("content").get<std::string>();
        const int id = lookup(text);
        require(entry.at("id").is_number_unsigned() && entry.at("id") == id && !special_[id] &&
                entry.at("special") == true && entry.at("single_word") == false &&
                entry.at("lstrip") == false && entry.at("rstrip") == false &&
                entry.at("normalized") == false, "Unsupported added token");
        bytes_[id] = text;
        special_[id] = true;
        markers_.push_back(id);
    }
    std::sort(markers_.begin(), markers_.end(), [&](int a, int b) { return bytes_[a].size() > bytes_[b].size(); });

    // GPT-2 represents printable bytes by their Unicode code points and assigns
    // the remaining bytes consecutive code points starting at U+0100.
    int next = 256;
    byte_ids_.fill(-1);
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const int cp = printable ? b : next++;
        const std::string symbol = cp < 128 ? std::string(1, char(cp))
            : std::string{char(0xc0 | (cp >> 6)), char(0x80 | (cp & 63))};
        // SmolLM2 omits some byte symbols and sets the BPE unknown token to null.
        if (!vocab.contains(symbol)) continue;
        const int id = lookup(symbol);
        require(!special_[id], "Special token overlaps byte alphabet");
        byte_ids_[b] = id;
        bytes_[id] = std::string(1, char(b));
    }

    // Reconstruct decoded bytes from the merge rules, without assuming any ID ordering.
    const auto& rules = model.at("merges");
    require(rules.is_array(), "Expected a list of BPE merges");
    merges_.reserve(rules.size());
    for (const auto& rule : rules) {
        const auto& text = rule.get_ref<const std::string&>();
        const auto space = text.find(' ');
        require(space != std::string::npos, "Invalid BPE merge");
        const auto left = text.substr(0, space), right = text.substr(space + 1);
        const int a = lookup(left), b = lookup(right), id = lookup(left + right);
        require(!bytes_[a].empty() && !bytes_[b].empty() && !special_[a] && !special_[b] &&
                !special_[id], "Invalid BPE merge operands");
        bytes_[id] = bytes_[a] + bytes_[b];
        require(merges_.emplace(pair_key(a, b), Merge{merges_.size(), id}).second, "Duplicate BPE merge");
    }
    for (const auto& bytes : bytes_) require(!bytes.empty(), "Unreachable BPE token");
}

void SmolLM2Tokenizer::encode_piece(std::string_view piece, std::vector<int>& ids) const {
    // Keep positions stable so equal-rank pairs merge left to right. Only the
    // two neighbors of a merge can introduce a new candidate.
    struct Symbol { int id; std::size_t prev, next; };
    std::vector<Symbol> symbols;
    symbols.reserve(piece.size());
    for (unsigned char byte : piece) {
        const auto id = byte_ids_[byte];
        if (id < 0) continue;
        const auto i = symbols.size();
        symbols.push_back({id, i ? i - 1 : 0, i + 1});
    }
    const auto n = symbols.size();
    if (!n) return;
    symbols.front().prev = n;
    using Candidate = std::pair<std::size_t, std::size_t>; // rank, left position
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
    const auto enqueue = [&](std::size_t i) {
        if (i == n || symbols[i].next == n) return;
        const auto found = merges_.find(pair_key(symbols[i].id, symbols[symbols[i].next].id));
        if (found != merges_.end()) pending.emplace(found->second.rank, i);
    };
    for (std::size_t i = 0; i < n; ++i) enqueue(i);
    while (!pending.empty()) {
        const auto [rank, i] = pending.top();
        pending.pop();
        auto& left = symbols[i];
        if (left.next == n) continue;
        auto& right = symbols[left.next];
        const auto found = merges_.find(pair_key(left.id, right.id));
        if (found == merges_.end() || found->second.rank != rank) continue;
        left.id = found->second.id;
        left.next = right.next;
        right.next = n;
        if (left.next != n) symbols[left.next].prev = i;
        enqueue(left.prev);
        enqueue(i);
    }
    for (std::size_t i = 0; i < n; i = symbols[i].next) ids.push_back(symbols[i].id);
}

std::vector<int> SmolLM2Tokenizer::encode(std::string_view text) const {
    std::vector<int> ids;
    const auto ordinary = [&](std::string_view part) {
        if (!part.empty()) {
            for (auto piece : tokenizer_unicode::split(part)) encode_piece(piece, ids);
        }
    };
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const auto match = std::find_if(markers_.begin(), markers_.end(), [&](int id) {
            const auto& marker = bytes_[id];
            return text[i] == marker.front() && text.substr(i, marker.size()) == marker;
        });
        if (match == markers_.end()) {
            ++i;
            continue;
        }
        ordinary(text.substr(start, i - start));
        ids.push_back(*match);
        i += bytes_[*match].size();
        start = i;
    }
    ordinary(text.substr(start));
    return ids;
}

std::string SmolLM2Tokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
    std::string bytes;
    for (int id : ids) {
        if (id < 0 || std::size_t(id) >= bytes_.size()) throw std::out_of_range("Invalid token ID");
        if (!skip_special_tokens || !special_[id]) bytes += bytes_[id];
    }
    // One Unicode character can span several tokens.
    return tokenizer_unicode::repair_utf8(bytes);
}
