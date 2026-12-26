#include "model/model.h"

#include <limits>
#include <stdexcept>

static Model cycle_model(std::size_t context, const std::vector<int>& eos) {
    ModelConfig config{3, 2, 2};
    config.max_position_embeddings = context;
    config.eos_token_ids = eos;
    // Zero projections preserve each embedding through the residual connections.
    // Each LM head row matches the preceding token's embedding, giving 0 -> 1 -> 2 -> 0.
    const std::vector<float> zero(4, 0.0f);
    const DecoderLayerWeights layer{{1, 1}, zero, zero, zero, zero, {1, 1}, zero, zero, zero};
    return Model(config, {1, 0, 0, 1, -1, -1}, {layer}, {1, 1}, {-1, -1, 1, 0, 0, 1});
}

static void expect(const std::vector<int>& actual, const std::vector<int>& expected, const char* error) {
    if (actual != expected) throw std::runtime_error(error);
}

int main() {
    const auto unlimited = cycle_model(0, {});
    const auto bounded = cycle_model(4, {});
    const auto multi_eos = cycle_model(6, {0, 2});
    const auto single_eos = cycle_model(0, {1});
    for (auto mode : {CacheMode::Enabled, CacheMode::Disabled}) {
        expect(unlimited.generate({0}, 0, mode), {0}, "Zero budget changed prompt");
        expect(unlimited.generate({0}, 4, mode), {0, 1, 2, 0, 1}, "Wrong token budget");
        expect(single_eos.generate({0}, 5, mode), {0, 1}, "Immediate EOS");
        expect(multi_eos.generate({2}, 9, mode), {2, 0}, "First EOS ID");
        expect(multi_eos.generate({0}, 9, mode), {0, 1, 2}, "Second EOS ID");
        expect(multi_eos.generate({0}, 1, mode), {0, 1}, "Budget before EOS");
        expect(bounded.generate({0, 1}, std::numeric_limits<std::size_t>::max(), mode),
               {0, 1, 2, 0}, "Context must cap budget before allocation");
        expect(bounded.generate({0, 1, 2}, 2, mode), {0, 1, 2, 0}, "Last context slot");
        expect(bounded.generate({0, 1, 2, 0}, 2, mode), {0, 1, 2, 0}, "Full context");
        for (auto budget : {0, 1}) {
            try {
                bounded.generate({0, 1, 2, 0, 1}, budget, mode);
                throw std::runtime_error("Oversized prompt accepted");
            } catch (const std::invalid_argument&) {
                // A prompt that already exceeds the context cannot be preserved.
            }
        }
    }
}
