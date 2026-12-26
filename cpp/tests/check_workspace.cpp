#include "demo_model.h"

#include <algorithm>
#include <stdexcept>

int main() {
    const auto model = make_demo_model();
    DecoderWorkspace work;
    // Shrinking after a long input checks that old rows never affect a shorter one.
    for (int length : {1, 4, 64, 256, 3}) {
        std::vector<int> ids;
        for (int i = 0; i < length; ++i) ids.push_back((i * i + i / 3) % 3);
        const auto generated = model.generate(ids, 5);
        if (generated != model.generate(ids, 5, CacheMode::Disabled)) {
            throw std::runtime_error("Cached and uncached token IDs differ");
        }
        auto state = model.start_sequence();
        auto chunk = ids;
        for (int step = 0; step < 5; ++step) {
            auto reference = model.embed_tokens(ids);
            work.hidden = reference;
            for (int i = 0; i < 2; ++i) {
                // The demo's stage path builds the full masked attention matrix.
                reference = model.layer(i).forward(reference);
                model.layer(i).forward_in_place(work);
                if (work.hidden != reference) {
                    throw std::runtime_error("In-place layer differs from full attention");
                }
            }
            const auto logits = model.logits(ids);
            const auto last = logits.end() - model.vocab_size();
            const auto& cached = model.next_logits(chunk, state);
            if (!std::equal(cached.begin(), cached.end(), last, logits.end())) {
                throw std::runtime_error("Cached logits differ from full-prefix logits");
            }
            ids.push_back(static_cast<int>(std::max_element(last, logits.end()) - last));
            chunk = {ids.back()};
        }
        if (ids != generated) throw std::runtime_error("Reused workspace changed generation");
    }

    const SamplingConfig sampling{1.5, 2, 0.95, 42};
    const std::vector<int> prompt{2, 0, 2, 1};
    if (model.generate(prompt, 20, CacheMode::Enabled, sampling) !=
        model.generate(prompt, 20, CacheMode::Disabled, sampling)) {
        throw std::runtime_error("Caching changed seeded generation");
    }

    // Split at a nonzero position to check RoPE offsets and masking within a chunk.
    LayerKVCache layer_cache;
    work.hidden = model.embed_tokens({2, 0});
    model.layer(0).forward_in_place(work, &layer_cache);
    work.hidden = model.embed_tokens({2, 1, 0});
    model.layer(0).forward_in_place(work, &layer_cache);
    const auto embedded = model.embed_tokens({2, 0, 2, 1, 0});
    if (layer_cache.keys != model.layer(0).rotary_query_key(embedded).keys ||
        layer_cache.values != model.layer(0).project_qkv(embedded).values) {
        throw std::runtime_error("Cached RoPE keys or values differ from full projection");
    }
    auto state = model.start_sequence();
    model.next_logits({2, 0}, state);
    const auto& scores = model.next_logits({2, 1, 0}, state);
    const auto full = model.logits({2, 0, 2, 1, 0});
    if (!std::equal(scores.begin(), scores.end(), full.end() - model.vocab_size(), full.end())) {
        throw std::runtime_error("Chunked prefill changed logits");
    }
}
