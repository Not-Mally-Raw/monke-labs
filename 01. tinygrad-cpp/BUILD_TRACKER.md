# `01. tinygrad-cpp` — Build Tracker

**Target:** Apple Silicon M2 (`clang++ -std=c++20 -O3 -march=native`)
**Active Gate:** Gate 1 (Scalar Autograd & PyTorch Parity) — **10 / 18 items (56%)**
**Gate 2 Status:** LOCKED (requires Gate 1 `verify.py` `< 1e-6` pass)

---

## GATE 1: Scalar Autograd & PyTorch Parity

### 1.1 `engine.hpp` (Complete — Compiled Cleanly)
- [x] Remove `using namespace std;`; qualify `std::pow`, `std::exp`, `std::log`, `std::tanh`, `std::vector`, `std::shared_ptr`, etc.
- [x] `Value::requires_grad()` guards `node && node->requires_grad`.
- [x] `backward()` guards `if ((*it)->requires_grad) (*it)->backward_fn();` and handles shared/diamond nodes cleanly via `+=`.
- [x] Fix binary `operator-` (`b_n->grad -= out_p->grad`) and add unary `operator-(const Value &a)`.
- [x] Fix `operator*` (`a_n->grad += b_val * out_p->grad`, `b_n->grad += a_val * out_p->grad`).
- [x] Fix `operator/` (`.data` field, not `.data()`, quotient rule `1/b` and `-a/b^2`, guard `b == 0`).
- [x] Implement `backward_fn` for `log` (guard `x <= 0`), `tanh` (`1 - out^2`), and `relu`.
- [x] Add thread-local/atomic counters (`g_nodes_created`, `g_edges_created`) to measure scalar heap overhead with vs. without `NoGradGuard`.

### 1.2 `nn.hpp` (In Progress)
- [x] `Neuron(nin, nonlin)` with fixed-seed `std::mt19937` initialization.
- [x] `Layer(nin, nout, nonlin)` and `MLP(nin, nouts)` (linear final layer) + `parameters()`.
- [ ] `MSELoss` and numerically stable `BCEWithLogitsLoss` (`max(0, z) - z*y + log(1 + exp(-|z|))`).
- [ ] `SGD(params, lr)` with `zero_grad()` and `step()` wrapped inside `NoGradGuard`.

### 1.3 `main.cpp`
- [ ] Finite-difference gradient check (`tol < 1e-6`) on diamond/compound ops (`x*x + 2*x`, `tanh`, `log(exp(x)+1)`, `/`).
- [ ] 100-epoch XOR / 2D training loop verifying monotonic loss convergence.
- [ ] Allocation comparison log: nodes & edges created during MLP forward with grad ON vs. `NoGradGuard`.

### 1.4 `autograd.py` + `verify.py`
- [ ] 1:1 Python mirror (`autograd.py`) matching C++ ops and `MLP`.
- [ ] `verify.py` runs identical multi-branch expression + 2-layer MLP step across C++, Python, and `torch.autograd`; asserts `max_abs_diff < 1e-6`.

---

## GATE 2: Inference Engineering Layer & M2 Benchmarks *(LOCKED)*

### 2.1 `infer.hpp`
- [ ] Contiguous `Tensor<T>` (flat `std::vector<T>`, `shape`, `strides`, zero-copy `view()`/`slice()`).
- [ ] Symmetric per-channel `INT8` quantization (`s_c = max(|W_c|) / 127.0f`, `q_c = clamp(round(W_c / s_c), -127, 127)`).
- [ ] 3 MatMul kernels: Naive `i-j-k` `FP32`, Cache-tiled `i-k-j` `FP32` (`TILE = 64`), `INT8` Weights × `FP32` Activations.
- [ ] Zero-allocation Ring-Buffer `KVCache` (`int8_t` buffer + per-token `float` scales, `O(1)` modulo `append()`, `memory_bytes()`).

### 2.2 `bench.cpp` + Quantization Quality Gate
- [ ] Decode (`B=1`, `[1, 1024] x [1024, 4096]`): latency (ms) + GB/s.
- [ ] Prefill (`B=256`, `[256, 1024] x [1024, 4096]`): latency (ms) + GFLOPS.
- [ ] Quantization quality check (`FP32` vs. `INT8` logits): Max Abs Error, Mean KL Divergence, Top-1 Argmax Agreement.

### 2.3 `README.md`
- [ ] Compile/run commands, PyTorch Parity Table (`< 1e-6`), Allocation Overhead Table, M2 Prefill/Decode + KV-Cache Footprint Benchmark Table.
