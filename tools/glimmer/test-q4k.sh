#!/usr/bin/env bash
# Run on an idle card. Reuse llama.cpp's CPU comparison, input generation and tolerances.
set -euo pipefail
bin=$(realpath -e target/glimmer-fast/bin)
src=$(realpath -e "$bin/../../src")
dir=$(mktemp -d target/glimmer-fast/test.XXXXXXXX)
trap 'rm -rf -- "$dir"' EXIT

# Limit the pinned upstream test harness to the shapes used by verification.
# Odd row counts exercise the shader tail. The 8-column tests include both
# full-size feed-forward products.
sed '/^static std::vector<std::unique_ptr<test_case>> make_test_cases_eval() {$/a\
    std::vector<std::unique_ptr<test_case>> glimmer_cases;\
    for (int n = 1; n <= 8; ++n) {\
        for (int k : {256, 6656, 19968}) {\
            int m = n == 8 && k > 256 ? (k == 6656 ? 19968 : 6656) : 129;\
            glimmer_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, n, k, {1,1}, {1,1}));\
        }\
    }\
    return glimmer_cases;' "$src/tests/test-backend-ops.cpp" > "$dir/test.cpp"
grep -q 'return glimmer_cases;' "$dir/test.cpp"
"${CXX:-c++}" -std=c++17 -O1 -DNDEBUG -I"$src/ggml/include" "$dir/test.cpp" \
    -L"$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -lggml-cpu -pthread -o "$dir/test"
LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}" "$dir/test" test -b Vulkan0 -o MUL_MAT 2>&1 | tee "$dir/result"
grep -q '24/24 tests passed' "$dir/result"
