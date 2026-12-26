#pragma once

#include "loaders/model_loader.h"

class GGUFLoader final : public SmolLM2Loader {
public:
    explicit GGUFLoader(const std::string& path, bool expand = false) : path_(path), expand_(expand) {}
    Model load_model() const override;

private:
    std::string path_;
    bool expand_;
};
