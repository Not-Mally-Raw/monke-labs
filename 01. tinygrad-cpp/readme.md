# tinygrad-cpp

tiny baby c++20 autograd + apple m2 inference toy built from scratch.
this project took a little more time than it should. but we cool.

## files (one-line vibe check)

- `engine.hpp` — tiny numbers that remember their math homework and do backward gradients + `NoGradGuard` when you say "shhh no gradients".
- `nn.hpp` — sticks those tiny numbers into neurons, layers, mlps, losses, and sgd so a brainlet net can learn stuff.
- `main.cpp` — checks math slopes, tests `NoGradGuard`, trains xor for 100 rounds, and spits json when asked nicely.
- `autograd.py` — same tiny number drama in python so we can argue with c++ and pytorch.
- `verify.py` — makes c++, python, and pytorch compare answers (`< 1e-6`) so nobody is making stuff up.
- `infer.hpp` — big grid boxes (`Tensor<T>`) with zero-copy views/slices, `INT8` squish math, three matmul speeds, and a looping `KVCache` ring. (be careful with this file)
- `honeybee.cpp` — times decode and prefill big grid multiplies on m2 and checks if `INT8` still picks the right top guess.
- `cli.cpp` — lazy script that compiles and runs gate 1 and gate 2 one after another so you dont type two commands.
- `BUILD_TRACKER.md` — checklist of what actually works vs what we lied about (we didnt lie, it all works).

## functions (one-line explainers)

### `engine.hpp`
- `Value` / `ValueNode` — holds one float, its gradient, who made it, and how to pass blame backward (`backward()`).
- `NoGradGuard` — flips a switch to stop recording backward graph edges while alive, then flips it back when it dies.
- `+`, `-`, `*`, `/`, `tanh`, `exp`, `log`, `relu` — does the normal math forward and leaves a tiny note telling gradients how to flow backward.

### `nn.hpp`
- `Neuron` — multiplies inputs by weights, adds bias, and squishes with `tanh` (unless told not to).
- `Layer` — a row of neurons all looking at the same input list.
- `MLP` — chains layers together from start to finish and hands back all weights/biases (`parameters()`).
- `MSELoss` / `BCEWithLogitsLoss` — measures how wrong the guess was compared to the real answer.
- `SGD` — wipes old gradients (`zero_grad()`) and nudges weights (`step()`) with `NoGradGuard` on.

### `main.cpp`
- `measure_us` / `percentile` — stops watches in microseconds and sorts times to find median/p95 speed.
- `finite_diff_check` — pokes `x` a tiny bit left/right (`eps`) to see if autograd matches numerical slope.
- `run_verify_json` — runs a fixed math expression and tiny mlp with fixed weights and prints raw json for `verify.py`.
- `gate1_main` — runs the whole gate 1 check: finite diffs, `NoGradGuard` edge drop, and 100-step xor training.

### `autograd.py`
- `no_grad` — context manager version of `NoGradGuard` using a global flag and `try/finally`.
- `Value` — python twin of c++ `Value` with dunder math ops and `backward()`.
- `Neuron` / `Layer` / `MLP` / `MSELoss` / `SGD` — python twins of the `nn.hpp` classes so parity tests have a python buddy.

### `verify.py`
- `run_cpp_verify` / `run_py_verify` / `run_torch_verify` — runs the exact same fixed expression and mlp in c++, `autograd.py`, and pytorch.
- `max_abs_diff` — finds the biggest gap between two lists of numbers.
- `main` — compiles `main.cpp`, runs all three frameworks, prints diffs, and yells `AssertionError` if any diff is greater than `1e-6`.

### `infer.hpp`
- `Tensor<T>` — flat vector box with `shape`, `strides`, and `offset` so `view()` and `slice()` share memory without copying arrays.
- `quantize_per_channel_int8` / `dequantize_per_channel_int8` — squishes each column's floats into `int8` using a scale factor, or stretches them back out.
- `matmul_ijk_fp32` — slow textbook triple loop (`i`, `j`, `k`) used as the baseline reference.
- `matmul_tiled_ikj_fp32` — chops `i`, `k`, `j` into `64` chunks so cache stays happier and goes way faster.
- `matmul_int8_fp32` — multiplies float inputs by `int8` weights and rescales each output column back to float.
- `KVCache` — fixed-size looping buffer (`append`, `get_chronological`, `clear`) that overwrites oldest tokens using modulo math.

### `honeybee.cpp`
- `measure_ms` — stopwatch in milliseconds for bigger matmul runs.
- `fill_so_american_tensor` — fills a tensor with random floats from a seeded generator.
- `max_abs_diff` / `mean_kl_divergence` / `top1_agreement` — checks how close `INT8` outputs and softmax probabilities/top picks are to `FP32`.
- `run_girl_so_in_love_suite` — runs decode (`[1, 1024] x [1024, 4096]`) and prefill (`[256, 1024] x [1024, 4096]`), prints ms and gflops, and checks `INT8` error.
- `run_pretty_sad_view_and_kv_checks` — tests zero-copy view/slice write-through and `KVCache` wrap-around on sample tokens.
- `honeybee_main` — prints and runs the view/kv check plus decode and prefill benchmarks.

### `cli.cpp`
- `main` — runs `clang++` + binary for `main.cpp` (gate 1), deletes `/tmp/tinygrad_g1`, runs `clang++` + binary for `honeybee.cpp` (gate 2), deletes `/tmp/tinygrad_g2`, and bails early if either fails.

## how it actually works (dumb version)

1. **gate 1 (scalar numbers):** every math step builds a tiny graph in memory (`engine.hpp` + `nn.hpp`). calling `backward()` walks backward and hands out gradients. `NoGradGuard` turns off graph building when you just want forward values or want to update weights in `SGD`. `verify.py` checks that c++, `autograd.py`, and pytorch agree.
2. **gate 2 (big grids + m2):** scalar nodes are too slow for big matrices, so `infer.hpp` uses flat `Tensor<T>` buffers and `view()`/`slice()` pointers instead of copying data. `matmul_tiled_ikj_fp32` reorders loops in `64`-sized tiles for better cache hits, `matmul_int8_fp32` uses per-channel `INT8` weights with `FP32` math, and `KVCache` wraps around like a circular track with `% max_seq_len`.

## `cli.cpp` guide (how to use it + how it works)

`cli.cpp` is a standalone c++ wrapper that shells out to `clang++` to build and run `main.cpp` first, then `honeybee.cpp` second, using `/tmp` binaries and cleaning them up right after.

### how to run `cli.cpp`

run from inside `01. tinygrad-cpp`:

```bash
clang++ -std=c++20 -O3 -march=native -Wall -Wextra -I. cli.cpp -o /tmp/tinygrad_cli && /tmp/tinygrad_cli && rm -f /tmp/tinygrad_cli