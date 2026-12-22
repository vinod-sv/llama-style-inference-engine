#pragma once

#include <istream>
#include <string>
#include <vector>

struct ChatMessage {
    std::string role;
    std::string content;
};

std::vector<ChatMessage> read_messages(std::istream& input);

class ChatTemplate {
public:
    explicit ChatTemplate(const std::string& tokenizer_config);
    std::string render(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const;
};
