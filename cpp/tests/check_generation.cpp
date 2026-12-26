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
    std::vector<int> streamed;
    std::vector<int> eos_ids;
    const auto collect = [&](int token, bool eos) {
        streamed.push_back(token);
        if (eos) eos_ids.push_back(token);
        return true;
    };
    unlimited.generate_stream({0}, 0, {}, collect);
    bounded.generate_stream({0, 1, 2, 0}, 2, {}, collect);
    expect(streamed, {}, "Stream emitted without available tokens");
    multi_eos.generate_stream({0}, 9, {}, collect);
    expect(streamed, {1, 2}, "Stream must include generated EOS only once");
    expect(eos_ids, {2}, "Stream flagged wrong EOS");
    streamed.clear();
    single_eos.generate_stream({0}, 1, {}, collect);
    expect(streamed, {1}, "Stream dropped the last budgeted token");
    expect(eos_ids, {2, 1}, "Stream missed EOS at token limit");
    streamed.clear();
    unlimited.generate_stream({0}, 6, {}, [&](int token, bool eos) {
        collect(token, eos);
        return streamed.size() < 2;
    });
    expect(streamed, {1, 2}, "Stream ignored callback cancellation");
    expect(eos_ids, {2, 1}, "Stream falsely flagged cancellation as EOS");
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
