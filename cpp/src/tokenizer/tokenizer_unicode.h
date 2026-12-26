#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace tokenizer_unicode {
// SmolLM2 applies Digits followed by ByteLevel. Views borrow the input bytes.
std::vector<std::string_view> split(std::string_view utf8);
std::string repair_utf8(std::string_view bytes);
}
