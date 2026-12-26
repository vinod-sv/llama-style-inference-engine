#include "demo_model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>

#ifdef TRACK_MEMORY
// Single-threaded demo. Count requested bytes for ordinary C++ allocations,
// excluding the tracking header, allocator overhead and pre-existing weights.
struct alignas(std::max_align_t) Header {
    std::size_t tracked_bytes;
};

static bool tracking = false;
static std::size_t allocations, live, peak;

void* operator new(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - sizeof(Header)) {
        throw std::bad_alloc();
    }
    void* storage = std::malloc(sizeof(Header) + bytes);
    if (!storage) throw std::bad_alloc();
    auto* header = new (storage) Header{tracking ? bytes : 0};
    if (tracking) {
        ++allocations;
        live += bytes;
        peak = std::max(peak, live);
    }
    return header + 1;
}

void operator delete(void* ptr) noexcept {
    if (!ptr) return;
    auto* header = static_cast<Header*>(ptr) - 1;
    live -= header->tracked_bytes;
    std::free(header);
}

void operator delete(void* ptr, std::size_t) noexcept {
    ::operator delete(ptr);
}
#endif

constexpr std::size_t steps = 5;

static void profile(const Model& model, const std::vector<int>& prompt,
                    CacheMode mode, const std::vector<int>& expected) {
    std::cout << prompt.size() << ',' << (mode == CacheMode::Enabled ? "enabled" : "disabled") << ',';
#ifdef TRACK_MEMORY
    allocations = peak = 0;
    tracking = true;
    {
        const auto result = model.generate(prompt, steps, mode);
        tracking = false;
        if (result != expected) throw std::runtime_error("Generation changed");
    }
    if (live != 0) throw std::runtime_error("Tracked allocations still live");
    std::cout << allocations << ',' << peak << '\n';
#else
    using Clock = std::chrono::steady_clock;
    std::array<double, 101> samples;
    for (auto& us : samples) {
        const auto start = Clock::now();
        const auto result = model.generate(prompt, steps, mode);
        const auto end = Clock::now();
        us = std::chrono::duration<double, std::micro>(end - start).count();
        if (result != expected) throw std::runtime_error("Generation changed");
    }
    std::sort(samples.begin(), samples.end());
    std::cout << samples[samples.size() / 2] << '\n';
#endif
}

int main() {
    const auto model = make_demo_model();
#ifdef TRACK_MEMORY
    std::cout << "prompt_tokens,kv_cache,allocations,peak_live_bytes\n";
#else
    std::cout << "prompt_tokens,kv_cache,median_us\n";
#endif
    for (int length : {4, 64, 256}) {
        std::vector<int> prompt;
        for (int i = 0; i < length; i += 4) {
            prompt.insert(prompt.end(), {2, 0, 2, 1});
        }
        // Warm up both paths and compare predictions outside the measurements.
        const auto expected = model.generate(prompt, steps, CacheMode::Disabled);
        if (model.generate(prompt, steps, CacheMode::Enabled) != expected) {
            throw std::runtime_error("KV cache changed generation");
        }
        profile(model, prompt, CacheMode::Disabled, expected);
        profile(model, prompt, CacheMode::Enabled, expected);
    }
}
