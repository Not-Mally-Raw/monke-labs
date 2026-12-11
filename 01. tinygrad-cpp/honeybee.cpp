#include "infer.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
// variables names might confuse ya, but this is the proof that i was sure
// listening to olivia rodrigo during writing this code.
template <typename Fn> double measure_ms(Fn &&fn) {
  auto t0 = Clock::now();
  fn();
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void fill_so_american_tensor(Tensor<float> &t, uint32_t seed, float lo = -1.0f,
                             float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  float *p = t.raw_data();
  std::size_t n = t.numel();
  for (std::size_t i = 0; i < n; ++i) {
    p[i] = dist(rng);
  }
}

double max_abs_diff(const Tensor<float> &a, const Tensor<float> &b) {
  assert(a.numel() == b.numel());
  const float *pa = a.raw_data() + a.offset;
  const float *pb = b.raw_data() + b.offset;
  double mx = 0.0;
  for (std::size_t i = 0; i < a.numel(); ++i) {
    double d =
        std::abs(static_cast<double>(pa[i]) - static_cast<double>(pb[i]));
    if (d > mx)
      mx = d;
  }
  return mx;
}

double mean_kl_divergence(const Tensor<float> &ref_logits,
                          const Tensor<float> &q_logits) {
  const std::size_t rows = ref_logits.shape[0];
  const std::size_t cols = ref_logits.shape[1];
  const float *rp = ref_logits.raw_data() + ref_logits.offset;
  const float *qp = q_logits.raw_data() + q_logits.offset;

  double sum_kl = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    const float *row_r = rp + r * cols;
    const float *row_q = qp + r * cols;

    float max_r = *std::max_element(row_r, row_r + cols);
    float max_q = *std::max_element(row_q, row_q + cols);

    double exp_sum_r = 0.0;
    double exp_sum_q = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
      exp_sum_r += std::exp(static_cast<double>(row_r[c] - max_r));
      exp_sum_q += std::exp(static_cast<double>(row_q[c] - max_q));
    }

    double row_kl = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
      double p_ref =
          std::exp(static_cast<double>(row_r[c] - max_r)) / exp_sum_r;
      double p_q = std::exp(static_cast<double>(row_q[c] - max_q)) / exp_sum_q;
      p_ref = std::max(p_ref, 1e-12);
      p_q = std::max(p_q, 1e-12);
      row_kl += p_ref * std::log(p_ref / p_q);
    }
    sum_kl += row_kl;
  }
  return sum_kl / static_cast<double>(rows);
}

double top1_agreement(const Tensor<float> &ref_logits,
                      const Tensor<float> &q_logits) {
  const std::size_t rows = ref_logits.shape[0];
  const std::size_t cols = ref_logits.shape[1];
  const float *rp = ref_logits.raw_data() + ref_logits.offset;
  const float *qp = q_logits.raw_data() + q_logits.offset;

  std::size_t matches = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    const float *row_r = rp + r * cols;
    const float *row_q = qp + r * cols;
    std::size_t arg_r =
        static_cast<std::size_t>(std::max_element(row_r, row_r + cols) - row_r);
    std::size_t arg_q =
        static_cast<std::size_t>(std::max_element(row_q, row_q + cols) - row_q);
    if (arg_r == arg_q)
      ++matches;
  }
  return static_cast<double>(matches) / static_cast<double>(rows);
}

struct PrettySadBenchRow {
  std::string phase;
  std::string kernel;
  std::size_t m, k, n;
  int iters;
  double avg_ms;
  double gflops;
};

void run_girl_so_in_love_suite(const std::string &phase, std::size_t m,
                               std::size_t k, std::size_t n, int iters,
                               bool run_ijk) {
  Tensor<float> acts_so_american({m, k}, 0.0f);
  Tensor<float> weights_girl_so_in_love({k, n}, 0.0f);
  Tensor<float> out_ijk({m, n}, 0.0f);
  Tensor<float> out_ikj({m, n}, 0.0f);
  Tensor<float> out_int8({m, n}, 0.0f);

  fill_so_american_tensor(acts_so_american, 101, -0.5f, 0.5f);
  fill_so_american_tensor(weights_girl_so_in_love, 202, -0.5f, 0.5f);
  QuantizedWeightINT8 honeybee_q =
      quantize_per_channel_int8(weights_girl_so_in_love);

  matmul_tiled_ikj_fp32<64>(acts_so_american, weights_girl_so_in_love, out_ikj);
  matmul_int8_fp32(acts_so_american, honeybee_q, out_int8);
  if (run_ijk) {
    matmul_ijk_fp32(acts_so_american, weights_girl_so_in_love, out_ijk);
    double diff_ikj_ijk = max_abs_diff(out_ikj, out_ijk);
    assert(diff_ikj_ijk < 1e-3);
  }

  double mae = max_abs_diff(out_ikj, out_int8);
  double kl = mean_kl_divergence(out_ikj, out_int8);
  double top1 = top1_agreement(out_ikj, out_int8);

  const double flops_per_call = 2.0 * static_cast<double>(m) *
                                static_cast<double>(k) * static_cast<double>(n);

  std::vector<PrettySadBenchRow> rows;

  if (run_ijk) {
    double ms = measure_ms([&]() {
      for (int it = 0; it < iters; ++it) {
        matmul_ijk_fp32(acts_so_american, weights_girl_so_in_love, out_ijk);
      }
    });
    double avg_ms = ms / static_cast<double>(iters);
    double gflops = (flops_per_call * static_cast<double>(iters)) / (ms * 1e6);
    rows.push_back({phase, "ijk_fp32", m, k, n, iters, avg_ms, gflops});
  }

  {
    double ms = measure_ms([&]() {
      for (int it = 0; it < iters; ++it) {
        matmul_tiled_ikj_fp32<64>(acts_so_american, weights_girl_so_in_love,
                                  out_ikj);
      }
    });
    double avg_ms = ms / static_cast<double>(iters);
    double gflops = (flops_per_call * static_cast<double>(iters)) / (ms * 1e6);
    rows.push_back(
        {phase, "tiled_ikj_64_fp32", m, k, n, iters, avg_ms, gflops});
  }

  {
    double ms = measure_ms([&]() {
      for (int it = 0; it < iters; ++it) {
        matmul_int8_fp32(acts_so_american, honeybee_q, out_int8);
      }
    });
    double avg_ms = ms / static_cast<double>(iters);
    double gflops = (flops_per_call * static_cast<double>(iters)) / (ms * 1e6);
    rows.push_back({phase, "int8_fp32", m, k, n, iters, avg_ms, gflops});
  }

  std::cout << "\n[" << phase << "] shape=[" << m << ", " << k << "] x [" << k
            << ", " << n << "] (iters=" << iters << ")\n";
  for (const auto &r : rows) {
    std::cout << "  " << std::left << std::setw(18) << r.kernel
              << " avg_ms=" << std::fixed << std::setprecision(4) << r.avg_ms
              << " gflops=" << std::setprecision(2) << r.gflops << "\n";
  }
  std::cout << "  int8 vs fp32 (tiled_ikj): max_abs_err=" << std::scientific
            << std::setprecision(3) << mae << " mean_kl=" << kl
            << " top1_agree=" << std::fixed << std::setprecision(4)
            << (top1 * 100.0) << "%\n";
}

void run_pretty_sad_view_and_kv_checks() {
  Tensor<float> base({2, 6}, 0.0f);
  for (std::size_t i = 0; i < 12; ++i) {
    base.raw_data()[i] = static_cast<float>(i);
  }
  Tensor<float> v = base.view({3, 4});
  Tensor<float> s = v.slice(0, 1, 3);
  assert(s.shape[0] == 2 && s.shape[1] == 4);
  assert(s.at({0, 0}) == 4.0f && s.at({1, 3}) == 11.0f);

  s.at({0, 0}) = 99.0f;
  assert(base.at({0, 4}) == 99.0f);

  const std::size_t cap = 4;
  const std::size_t hdim = 2;
  KVCache pretty_sad_kv(cap, hdim);
  for (int t = 0; t < 7; ++t) {
    float k_tok[2] = {static_cast<float>(t * 10),
                      static_cast<float>(t * 10 + 1)};
    float v_tok[2] = {static_cast<float>(-t), static_cast<float>(t)};
    pretty_sad_kv.append(k_tok, v_tok);
  }
  assert(pretty_sad_kv.size == 4);

  std::vector<float> out_k, out_v;
  pretty_sad_kv.get_chronological(out_k, out_v);
  assert(out_k[0] == 30.0f && out_k[1] == 31.0f);
  assert(out_k[6] == 60.0f && out_k[7] == 61.0f);
  assert(out_v[0] == -3.0f && out_v[6] == -6.0f);

  std::cout << "\nview/slice & ring KVCache checks passed (retained tokens "
               "t=3..6).\n";
}

int main() {
  std::cout << "tinygrad-cpp gate 2 inference & m2 benchmark (honeybee.cpp)\n";
  std::cout << "you seem pretty sad for a girl so in love (so american nod)\n";
  std::cout << "damn liv you didn't need to babygirlify me with a song, that "
               "kinda hurts my ego lmfao. but it's soo tender.\n";
  std::cout << "out of all the ways you could call me by a nickname, a "
               "honeybear is the worst one dude.\n";

  run_pretty_sad_view_and_kv_checks();

  run_girl_so_in_love_suite("decode", 1, 1024, 4096, 200, true);
  run_girl_so_in_love_suite("prefill", 256, 1024, 4096, 10, false);

  return 0;
}