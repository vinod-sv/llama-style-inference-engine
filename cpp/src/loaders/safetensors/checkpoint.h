#pragma once

#include "loaders/model_loader.h"

#include <filesystem>
#include <optional>
#include <string>

// Hugging Face directory with Llama weights and SmolLM2 text processing.
class SafeTensorsLoader final : public ModelLoader {
public:
    std::filesystem::path directory = "checkpoints/SmolLM2-135M-Instruct";
    std::optional<std::string> config_file, weights_file, tokenizer_file, template_file;

    Model load_model() const override;
    std::unique_ptr<Tokenizer> load_tokenizer() const override;
    std::unique_ptr<ChatTemplate> load_chat_template() const override;
};
