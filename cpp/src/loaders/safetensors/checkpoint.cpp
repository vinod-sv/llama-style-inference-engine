#include "loaders/safetensors/checkpoint.h"
#include "tokenizer/smollm2.h"
#include "loaders/safetensors/safetensors.h"

#include <utility>

std::unique_ptr<Tokenizer> SafeTensorsLoader::load_tokenizer() const {
    return std::make_unique<SmolLM2Tokenizer>(tokenizer_file.value_or((directory / "tokenizer.json").string()));
}

std::unique_ptr<ChatTemplate> SafeTensorsLoader::load_chat_template() const {
    return std::make_unique<SmolLM2ChatTemplate>(template_file.value_or((directory / "tokenizer_config.json").string()));
}

Model SafeTensorsLoader::load_model() const {
    const auto config_path = config_file.value_or((directory / "config.json").string());
    const auto weights_path = weights_file.value_or((directory / "model.safetensors").string());
    auto config = ModelConfig::load(config_path);
    SafeTensors file(weights_path);
    const auto width = config.hidden_size;
    const auto kv_width = config.num_key_value_heads * config.head_dim();
    const auto ffn = config.intermediate_size;
    const std::vector<std::size_t> table_shape{config.vocab_size, width};
    auto embeddings = file.take("model.embed_tokens.weight", table_shape);
    auto norm = file.take("model.norm.weight", {width});
    std::vector<float> head;
    if (!config.tie_word_embeddings || file.contains("lm_head.weight")) {
        head = file.take("lm_head.weight", table_shape);
    }

    std::vector<DecoderLayerWeights> layers;
    for (std::size_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".";
        auto& layer = layers.emplace_back();
        // PyTorch linear weights already store one output feature per row [out, in].
        layer.pre_attention_rmsnorm_scale = file.take(prefix + "input_layernorm.weight", {width});
        layer.q_proj = file.take(prefix + "self_attn.q_proj.weight", {width, width});
        layer.k_proj = file.take(prefix + "self_attn.k_proj.weight", {kv_width, width});
        layer.v_proj = file.take(prefix + "self_attn.v_proj.weight", {kv_width, width});
        layer.o_proj = file.take(prefix + "self_attn.o_proj.weight", {width, width});
        layer.post_attention_rmsnorm_scale = file.take(prefix + "post_attention_layernorm.weight", {width});
        layer.gate_proj = file.take(prefix + "mlp.gate_proj.weight", {ffn, width});
        layer.up_proj = file.take(prefix + "mlp.up_proj.weight", {ffn, width});
        layer.down_proj = file.take(prefix + "mlp.down_proj.weight", {width, ffn});
    }
    file.require_empty();
    return Model(std::move(config), std::move(embeddings), std::move(layers), std::move(norm), std::move(head));
}
