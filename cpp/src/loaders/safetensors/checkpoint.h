#pragma once

#include "loaders/model_loader.h"

// Hugging Face directory with Llama weights and SmolLM2 text processing.
class SafeTensorsLoader final : public SmolLM2Loader {
public:
    std::optional<std::string> config_file, weights_file;

    Model load_model() const override;
};
