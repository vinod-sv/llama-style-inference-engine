#include "inference/conversation.h"
#include "demo_model.h"
#include "loaders/model_loader.h"

#include <stdexcept>

namespace {
class DigitTokenizer final : public Tokenizer {
public:
    std::size_t vocab_size() const override { return 3; }
    std::vector<int> encode(std::string_view text) const override {
        std::vector<int> ids;
        for (char c : text) ids.push_back(c - '0');
        return ids;
    }
    std::string decode(const std::vector<int>& ids, bool) const override {
        std::string text;
        for (int id : ids) text += std::to_string(id);
        return text;
    }
};

class DigitChat final : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& messages, bool prompt) const override {
        return messages.back().content + (prompt ? "1" : "");
    }
};

class DemoLoader final : public ModelLoader {
public:
    Model load_model() const override { return make_demo_model(); }
    std::unique_ptr<Tokenizer> load_tokenizer() const override {
        return std::make_unique<DigitTokenizer>();
    }
    std::unique_ptr<ChatTemplate> load_chat_template() const override {
        ++template_requests;
        return std::make_unique<DigitChat>();
    }
    mutable int template_requests = 0;
};
}

int main() {
    DemoLoader loader;
    const auto raw = load_text_model(loader, false);
    if (raw.chat || loader.template_requests) throw std::runtime_error("Completion requested a template");

    const auto bundle = load_text_model(DemoLoader{}, true);
    Conversation chat(bundle.model, *bundle.tokenizer, *bundle.chat, std::nullopt, 1);
    const auto reply = chat.send("20");
    const std::vector<int> expected{2, 0, 1};
    if (reply.prompt_ids != expected || reply.text != std::to_string(raw.model.greedy_next_token(expected)))
        throw std::runtime_error("Alternate loader, template or tokenizer produced a different turn");
}
