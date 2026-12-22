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
            ids.push_back(static_cast<int>(std::max_element(last, logits.end()) - last));
        }
        if (ids != generated) throw std::runtime_error("Reused workspace changed generation");
    }
}
