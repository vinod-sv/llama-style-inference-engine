#pragma once

#include "tokenizer/chat_template.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

#include <memory>

// The returned components own their data and can outlive the loader.
struct TextModel {
    Model model;
    std::unique_ptr<Tokenizer> tokenizer;
    std::unique_ptr<ChatTemplate> chat;
};

class ModelLoader {
public:
    virtual ~ModelLoader() = default;
    virtual Model load_model() const = 0;
    virtual std::unique_ptr<Tokenizer> load_tokenizer() const = 0;
    virtual std::unique_ptr<ChatTemplate> load_chat_template() const = 0;
};

TextModel load_text_model(const ModelLoader& loader, bool with_chat);
