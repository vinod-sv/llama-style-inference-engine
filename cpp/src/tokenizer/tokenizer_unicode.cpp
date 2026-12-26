#include "tokenizer/tokenizer_unicode.h"

#ifdef _WIN32
#include <icu.h>
#else
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#endif

#include <stdexcept>

namespace tokenizer_unicode {
namespace {
enum class Kind { number, letter, space, other };

Kind next_kind(std::string_view text, std::size_t& pos) {
    UChar32 c;
    U8_NEXT(text.data(), pos, text.size(), c);
    if (c < 0) throw std::invalid_argument("Tokenizer input is not valid UTF-8");
    const auto mask = U_GET_GC_MASK(c);
    if (mask & U_GC_N_MASK) return Kind::number;
    if (mask & U_GC_L_MASK) return Kind::letter;
    if (u_isUWhiteSpace(c)) return Kind::space;
    return Kind::other;
}

std::size_t piece_length(std::string_view text) {
    // ByteLevel gives contractions priority only at the start of a match.
    if (text.front() == '\'') {
        for (std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
            if (text.substr(0, suffix.size()) == suffix) return suffix.size();
        }
    }
    std::size_t end = 0;
    auto kind = next_kind(text, end);
    if (kind == Kind::number) return end;
    std::size_t last = 0;
    while (end < text.size()) {
        auto after = end;
        const auto next = next_kind(text, after);
        if (next != kind) {
            // Digits splits first, so all whitespace before a number is trailing.
            if (kind != Kind::space || next == Kind::number) break;
            // ByteLevel's \s+(?!\S) leaves one character before a non-space.
            if (last != 0) return last;
            // Only a literal ASCII space can prefix a letter or punctuation run.
            if (text.front() != ' ') break;
            kind = next;
        }
        last = end;
        end = after;
    }
    return end;
}
}  // namespace

std::vector<std::string_view> split(std::string_view utf8) {
    std::vector<std::string_view> pieces;
    while (!utf8.empty()) {
        const auto length = piece_length(utf8);
        pieces.push_back(utf8.substr(0, length));
        utf8.remove_prefix(length);
    }
    return pieces;
}

std::string repair_utf8(std::string_view bytes) {
    // Individual tokens can end mid-character. Repair only after joining their bytes.
    std::string result;
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < bytes.size();) {
        const auto before = pos;
        UChar32 c;
        U8_NEXT(bytes.data(), pos, bytes.size(), c);
        if (c < 0) {
            result.append(bytes.substr(start, before - start));
            result.append("\xef\xbf\xbd");
            start = pos;
        }
    }
    result.append(bytes.substr(start));
    return result;
}
}  // namespace tokenizer_unicode
