# Marrow build, test, and benchmark recipes (Blood 0.0.30).
# Local builds use Blood's default x86-64-v3 (AVX2) target on x86-64; set BLOOD_CPU=generic
# for portable baseline binaries (used by the default Nix package; see `.#marrow-avx2` for AVX2).
# NOTE: Do NOT set BLOOD_CPU=native under Nix's clang-wrapper (falls back to x86-64 SSE2).

check:
    blood check

test:
    blood test

lint:
    blood lint

build:
    blood build marrow.main --release -o target/marrow

info:
    blood run --release marrow.main -- info

bench:
    blood run --release marrow.main -- bench

bench-tf32:
    MARROW_CUDA_TF32=1 blood run --release marrow.main -- bench

gen-ptx:
    bash scripts/gen_cuda_ptx.sh

ci: check test
