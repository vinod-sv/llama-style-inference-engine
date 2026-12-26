#pragma once

#include "tokenizer/chat_template.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

#include <memory>
#include <filesystem>
#include <optional>
#include <string>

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

// Both weight formats can use the same external SmolLM2 tokenizer files.
class SmolLM2Loader : public ModelLoader {
public:
    std::filesystem::path directory = "checkpoints/SmolLM2-135M-Instruct";
    std::optional<std::string> tokenizer_file, template_file;
    std::unique_ptr<Tokenizer> load_tokenizer() const override;
    std::unique_ptr<ChatTemplate> load_chat_template() const override;
};

TextModel load_text_model(const ModelLoader& loader, bool with_chat);
