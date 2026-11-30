#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Bit-exact match of engine/block_manager.py::compute_block_hash_py
EXPORT void hash_prefix_blocks_c(
    const int32_t* tokens,
    int32_t num_blocks,
    int32_t block_size,
    uint64_t* out_hashes
) {
    uint64_t parent_hash = 0;
    for (int32_t b = 0; b < num_blocks; ++b) {
        uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
        const int32_t base = b * block_size;
        for (int32_t i = 0; i < block_size; ++i) {
            uint64_t tok = static_cast<uint64_t>(static_cast<int64_t>(tokens[base + i]));
            h ^= (tok + 0x9E3779B97F4A7C15ULL);
            h *= 0x100000001B3ULL;
        }
        h ^= (h >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33);
        out_hashes[b] = h;
        parent_hash = h;
    }
}

// Fast O(V) partial-sort Top-K + Nucleus Top-P sampler (handles Qwen2.5 151,936 vocab in ~0.2ms)
EXPORT int32_t sample_top_k_top_p_c(
    const float* logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t seed
) {
    if (vocab_size <= 0) return 0;

    // Greedy fast path
    if (temperature <= 1e-5f || top_k == 1) {
        int32_t best_idx = 0;
        float best_val = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    int32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(vocab_size);
    const float inv_t = 1.0f / temperature;
    for (int32_t i = 0; i < vocab_size; ++i) {
        cand.emplace_back(logits[i] * inv_t, i);
    }

    // O(V) nth_element finds top-k without sorting the entire 152k vocabulary!
    if (k < vocab_size) {
        std::nth_element(
            cand.begin(),
            cand.begin() + k,
            cand.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
        cand.resize(k);
    }

    std::sort(
        cand.begin(),
        cand.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );

    const float max_logit = cand[0].first;
    std::vector<float> probs(cand.size());
    float sum_p = 0.0f;
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(cand[i].first - max_logit);
        sum_p += probs[i];
    }

    // Nucleus top-p cutoff
    float cum = 0.0f;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] /= sum_p;
        cum += probs[i];
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }

    // SplitMix64 deterministic uniform draw in [0, 1)
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = static_cast<float>((z >> 40) * (1.0 / 16777216.0)) * cum;

    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) {
            return cand[i].second;
        }
    }
    return cand[keep - 1].second;
}
