#include "loaders/model_loader.h"

#include <stdexcept>
#include <utility>

TextModel load_text_model(const ModelLoader& loader, bool with_chat) {
    auto tokenizer = loader.load_tokenizer();
    if (!tokenizer) throw std::invalid_argument("Missing tokenizer");
    auto chat = with_chat ? loader.load_chat_template() : nullptr;
    if (with_chat && !chat) throw std::invalid_argument("Missing chat template");
    auto model = loader.load_model();
    if (model.vocab_size() != tokenizer->vocab_size()) {
        throw std::invalid_argument("Model and tokenizer vocabulary sizes differ");
    }
    return {std::move(model), std::move(tokenizer), std::move(chat)};
}
