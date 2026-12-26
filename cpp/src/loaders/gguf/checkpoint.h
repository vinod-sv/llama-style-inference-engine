#pragma once

#include "loaders/model_loader.h"

class GGUFLoader final : public SmolLM2Loader {
public:
    explicit GGUFLoader(const std::string& path) : path_(path) {}
    Model load_model() const override;

private:
    std::string path_;
};
