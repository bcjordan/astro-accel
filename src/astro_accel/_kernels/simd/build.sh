#!/bin/bash
set -eu
flags=(-std=c++17 -fno-math-errno -O3 -ffp-contract=off -fopenmp -fPIC -Wall -Wno-maybe-uninitialized -Wno-uninitialized)
g++ "${flags[@]}" -c "$1/checkasm_astro.cpp" -o dispatch.o
g++ "${flags[@]}" -fno-tree-vectorize -DSIMD=0 -DVARIANT=scalar -c "$1/variants.cpp" -o scalar.o
g++ "${flags[@]}" -mavx2 -mfma -DSIMD=2 -DVARIANT=avx2 -c "$1/variants.cpp" -o avx2.o
g++ "${flags[@]}" -mavx2 -mfma -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mavx512vnni -DSIMD=5 -DVARIANT=avx512 -c "$1/variants.cpp" -o avx512.o
g++ -shared -fopenmp dispatch.o scalar.o avx2.o avx512.o -lmvec -o kernels.so
