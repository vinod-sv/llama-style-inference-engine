#include "demo_model.h"

#include <utility>

// Fixed weights stand in for a checkpoint. Keep them in sync with check_decoder_stages.py.
Model make_demo_model() {
    ModelConfig config{3, 4, 6};  // Three vocabulary entries, four hidden features, six FFN features.
    std::vector<float> embedding_weights = {
         0.5f, -1.0f,  2.0f,  1.0f,  // token 0
        -0.5f,  1.5f,  0.0f, -1.0f,  // token 1
         3.0f,  0.0f, -2.5f,  0.5f,  // token 2
    };
    config.num_hidden_layers = 2;
    std::vector<DecoderLayerWeights> layers(config.num_hidden_layers);
    auto& layer = layers.front();
    layer.pre_attention_rmsnorm_scale = {1.0f, 0.5f, 1.5f, 1.0f};
    layer.post_attention_rmsnorm_scale = {0.75f, 1.25f, 0.5f, 1.5f};
    // Each row of W defines one output feature. linear() computes X @ W.T.
    // Q, K and V project normalized token rows. O projects the weighted sum of V.
    layer.q_proj = {1, 0, 1, 0,
                    0, 1, 0, 1,
                    1, 1, 0, 0,
                    0, 0, 0, 1};
    layer.k_proj = {0, 1, 0, 0,
                    1, 0, -1, 0,
                    0, 0, 1, 1,
                    1, 0, 0, 1};
    layer.v_proj = {1, 0, 0, 0,
                    0, 1, 1, 0,
                    -1, 0, 1, 0,
                    0, 0, 0, 1};
    layer.o_proj = {1, 0, 0, 1,
                    0, 1, -1, 0,
                    1, 0, 1, 0,
                    0, 1, 0, 1};
    layer.gate_proj = {1, 0, 0, 1,
                       0, 1, -1, 0,
                       1, 0, 1, 0,
                       0, -1, 0, 1,
                       -1, 1, 0, 0,
                       0, 0, 1, 1};
    layer.up_proj = {1, 1, 0, 0,
                     0, 0, 1, -1,
                     0, 1, 0, 1,
                     1, 0, -1, 0,
                     0, 1, 1, 0,
                     -1, 0, 0, 1};
    layer.down_proj = {1, 0, 1, 0, -1, 0,
                       0, 1, 0, -1, 0, 1,
                       1, -1, 0, 0, 1, 0,
                       0, 0, 1, 1, 0, -1};
    for (auto* projection : {&layer.gate_proj, &layer.up_proj, &layer.down_proj}) {
        for (float& weight : *projection) {
            weight *= 0.5f;
        }
    }
    // Negate only the second layer's attention output weights so the reference check
    // can detect running the first layer twice or reversing the layer order.
    layers[1] = layer;
    for (float& weight : layers[1].o_proj) {
        weight = -weight;
    }
    std::vector<float> final_rmsnorm_scale = {1.25f, 0.75f, 1.0f, 0.5f};
    std::vector<float> lm_head = {
         1.0f, 0.0f, -0.5f,  0.25f,  // token 0
         0.0f, 1.0f,  0.5f, -1.0f,   // token 1
        -0.5f, 0.25f, 1.0f,  0.0f,   // token 2
    };
    return Model(config, std::move(embedding_weights), std::move(layers),
                 std::move(final_rmsnorm_scale), std::move(lm_head));
}
