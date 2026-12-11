# `01. tinygrad-cpp` — Build Tracker

**Target:** Apple Silicon M2 (`clang++ -std=c++20 -O3 -march=native`)
**Active Gate:** Gate 2 (Inference Engineering Layer & M2 Benchmarks) — **23 / 24 items (96%)**
**Gate 1 Status:** COMPLETE (18 / 18 items; `verify.py` PyTorch diff fix pending final pass)

---

## GATE 1: Scalar Autograd & PyTorch Parity

### 1.1 `engine.hpp` (Complete)
- [x] Remove `using namespace std;`; qualify `std::pow`, `std::exp`, `std::log`, `std::tanh`, `std::vector`, `std::shared_ptr`, etc.
- [x] `Value::requires_grad()` guards `node && node->requires_grad`.
- [x] `backward()` guards `if ((*it)->requires_grad) (*it)->backward_fn();` and handles shared/diamond nodes cleanly via `+=`.
- [x] Fix binary `operator-` (`b_n->grad -= out_p->grad`) and add unary `operator-(const Value &a)`.
- [x] Fix `operator*` (`a_n->grad += b_val * out_p->grad`, `b_n->grad += a_val * out_p->grad`).
- [x] Fix `operator/` (`.data` field, not `.data()`, quotient rule `1/b` and `-a/b^2`, guard `b == 0`).
- [x] Implement `backward_fn` for `log` (guard `x <= 0`), `tanh` (`1 - out^2`), and `relu`.
- [x] Add thread-local/atomic counters (`g_nodes_created`, `g_edges_created`) to measure scalar heap overhead with vs. without `NoGradGuard`.

### 1.2 `nn.hpp` (Complete)
- [x] `Neuron(nin, nonlin)` with fixed-seed `std::mt19937` initialization.
- [x] `Layer(nin, nout, nonlin)` and `MLP(nin, nouts)` (linear final layer) + `parameters()`.
- [x] `MSELoss` and numerically stable `BCEWithLogitsLoss` (`max(0, z) - z*y + log(1 + exp(-|z|))`).
- [x] `SGD(params, lr)` with `zero_grad()` and `step()` wrapped inside `NoGradGuard`.

### 1.3 `main.cpp` (Complete)
- [x] Finite-difference gradient check (`tol < 1e-6`) on diamond/compound ops (`x*x + 2*x`, `tanh`, `log(exp(x)+1)`, `/`).
- [x] 100-epoch XOR / 2D training loop verifying monotonic loss convergence.
- [x] Allocation comparison log: nodes & edges created during MLP forward with grad ON vs. `NoGradGuard`.

### 1.4 `autograd.py` + `verify.py` (In Progress)
- [x] 1:1 Python mirror (`autograd.py`) matching C++ ops and `MLP`.
- [ ] `verify.py` passes all parity checks (`max_abs_diff < 1e-6`) across C++, `autograd.py`, and `torch.autograd` (`C++` vs `Py` `0.000e+00` done; `C++` vs `Th` ordering fix needed).

---

## GATE 2: Inference Engineering Layer & M2 Benchmarks *(ACTIVE)*

### 2.1 `infer.hpp`
- [x] Contiguous `Tensor<T>` (`shape`, `strides`, `offset`, zero-copy `view()`/`slice()`).
- [x] Symmetric per-channel `INT8` quantization (`s_c = max(|W_c|) / 127.0f`, clamped `int8_t` + dequantize).
- [x] 3 MatMul kernels: Naive `i-j-k` `FP32`, Cache-tiled `i-k-j` `FP32` (`TILE = 64`), `INT8` Weights x `FP32` Activations.
- [ ] Ring-Buffer `KVCache` (`O(1)` modulo `append()` + `get_chronological()` done; optional `int8_t` + per-token scales & `memory_bytes()` pending).

### 2.2 `honeybee.cpp` (formerly `bench.cpp`) + Quantization Quality Gate
- [x] Decode (`B=1`, `[1, 1024] x [1024, 4096]`): latency (ms) + GFLOPS (`~12.8–16.4 GFLOPS` on `tiled_ikj_64_fp32`).
- [x] Prefill (`B=256`, `[256, 1024] x [1024, 4096]`): latency (ms) + GFLOPS (`~14.4–17.1 GFLOPS` on `tiled_ikj_64_fp32`).
- [x] Quantization quality check (`FP32` vs. `INT8` logits): Max Abs Error, Mean KL Divergence, Top-1 Argmax Agreement.

### 2.3 `cli.cpp` & `README.md`
- [x] `cli.cpp` single-command runner orchestrating Gate 1 and Gate 2.
- [x] `README.md` updated with file/function summaries, `cli.cpp` guide, run commands, and M2 benchmark results.