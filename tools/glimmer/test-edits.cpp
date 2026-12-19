// Compile against the patched header under target/glimmer-fast. No model needed.
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

using llama_token = int32_t;
using llama_tokens = std::vector<llama_token>;
#include "glimmer-edit.h"

static llama_tokens rows(const llama_tokens & field, int changes) {
    llama_tokens seq;
    for (int i = 0; i < 48; ++i) {
        seq.insert(seq.end(), {100 + i, 1, 2, 3, 4, 5, 6});
        if (i < changes) {
            seq.insert(seq.end(), field.begin(), field.end());
        } else {
            seq.push_back(7);
        }
        seq.insert(seq.end(), {8, 9, 10, 11, 12, 13});
    }
    return seq;
}

static llama_tokens propose(const llama_tokens & source, const llama_tokens & edited,
                            size_t at, size_t cap) {
    auto history = source;
    history.push_back(-1);
    history.insert(history.end(), edited.begin(), edited.begin() + at - 1);
    return draft_repeated_edit(history, edited.at(at - 1), cap);
}

static void test_sparse_changes() {
    llama_tokens source(512);
    for (size_t i = 0; i < source.size(); ++i) source[i] = i;
    for (int add = 0; add <= 6; ++add) {
        for (int del = 0; del <= 6; ++del) {
            if (add + del == 0) continue;
            auto edited = source;
            edited.erase(edited.begin() + 80, edited.begin() + 80 + del);
            edited.insert(edited.begin() + 80, add, -2);
            for (int suffix : {5, 6, 15, 31, 32}) {
                const size_t at = 80 + add + suffix;
                auto history = source;
                history.insert(history.end(), edited.begin(), edited.begin() + at - 1);
                auto draft = draft_after_change(history, edited.at(at - 1), 127);
                if (suffix < 6 || suffix >= 32) {
                    assert(draft.empty());
                } else {
                    assert(draft.size() == 127);
                    assert(std::equal(draft.begin(), draft.end(), edited.begin() + at));
                }
            }
        }
    }
}

int main() {
    test_sparse_changes();
    const auto source = rows({}, 0);
    for (const auto & replacement : std::vector<llama_tokens>{{}, {17}, {7, 18}, {19, 20, 21}}) {
        const auto edited = rows(replacement, 48);
        size_t successes = 0;
        for (size_t at = 48; at < 125; ++at) {
            for (size_t cap : {16, 31, 127}) {
                const auto draft = propose(source, edited, at, cap);
                if (draft.empty()) continue;
                assert(draft.size() == cap);
                assert(std::equal(draft.begin(), draft.end(), edited.begin() + at));
                ++successes;
            }
        }
        assert(successes > 0);
    }
    // A single change provides too little evidence for a replacement.
    assert(propose(source, rows({17}, 1), 48, 127).empty());
    assert(propose(source, source, 48, 127).empty());
    assert(draft_repeated_edit({}, 1, 127).empty());

    std::mt19937 gen(123);
    for (size_t n = 0; n < 1500; n++) {
        llama_tokens history(n);
        const int alphabet = 1 + n % 13;
        for (auto & token : history) token = gen() % alphabet;
        const size_t cap = gen() % 128;
        const auto draft = draft_repeated_edit(history, gen() % alphabet, cap);
        assert(draft.size() <= cap);
        assert(draft_after_change(history, gen() % alphabet, cap).size() <= cap);
    }
}
