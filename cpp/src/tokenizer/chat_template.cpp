#include "tokenizer/smollm2.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
constexpr char default_system[] =
    "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
constexpr char assistant_prompt[] = "<|im_start|>assistant\n";
}

SmolLM2ChatTemplate::SmolLM2ChatTemplate(const std::string& tokenizer_config) {
    std::ifstream file(tokenizer_config);
    if (!file) throw std::runtime_error("Cannot open tokenizer config: " + tokenizer_config);
    const auto config = nlohmann::json::parse(file);
    const auto source = config.find("chat_template");
    if (source == config.end() || source->is_null() || *source == "") {
        throw std::invalid_argument("Missing chat_template in " + tokenizer_config);
    }

    // Only dispatch the exact SmolLM2 template to the native renderer below.
    // Even whitespace changes in Jinja literals can change prompt token IDs.
    const std::string supported =
        std::string("{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '")
        + default_system + "' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
        "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '"
        + assistant_prompt + "' }}{% endif %}";
    if (*source != supported) throw std::invalid_argument("Unsupported chat_template in " + tokenizer_config);
}

std::vector<ChatMessage> read_messages(std::istream& input) {
    const auto data = nlohmann::json::parse(input);
    if (!data.is_array()) throw std::invalid_argument("Expected a JSON array of chat messages");
    std::vector<ChatMessage> messages;
    for (const auto& item : data) {
        if (!item.contains("role") || !item["role"].is_string() ||
            !item.contains("content") || !item["content"].is_string()) {
            throw std::invalid_argument("Each message requires string role and content fields");
        }
        messages.push_back({item["role"].get<std::string>(), item["content"].get<std::string>()});
    }
    return messages;
}

std::string SmolLM2ChatTemplate::render(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const {
    if (messages.empty()) throw std::invalid_argument("Expected at least one chat message");
    std::string prompt;
    if (messages.front().role != "system") prompt += default_system;
    for (const auto& message : messages) {
        prompt += "<|im_start|>";
        prompt += message.role;
        prompt += '\n';
        prompt += message.content;
        prompt += "<|im_end|>\n";
    }
    if (add_generation_prompt) prompt += assistant_prompt;
    return prompt;
}
