#include "engine.hpp"
#include "nn.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename Fn> double measure_us(Fn &&fn) {
  auto t0 = Clock::now();
  fn();
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

double percentile(std::vector<double> v, double p) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  double idx = p * static_cast<double>(v.size() - 1);
  std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
  double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double finite_diff_check(const std::function<Value(const Value &)> &f,
                         double x_val, double eps = 1e-6,
                         double *out_num_grad = nullptr,
                         double *out_ad_grad = nullptr) {
  Value x_ad(x_val);
  Value y_ad = f(x_ad);
  y_ad.backward();
  double ad_g = x_ad.grad();

  Value y_plus = f(Value(x_val + eps));
  Value y_minus = f(Value(x_val - eps));
  double num_g = (y_plus.data() - y_minus.data()) / (2.0 * eps);

  if (out_num_grad)
    *out_num_grad = num_g;
  if (out_ad_grad)
    *out_ad_grad = ad_g;
  return std::abs(ad_g - num_g);
}

int run_verify_json() {
  Value x(0.75);
  Value expr = (x * x + Value(2.0) * x) * tanh(Value(1.5) * x - Value(0.25)) +
               log(exp(x) + Value(1.0)) / (x + Value(1.2));
  expr.backward();

  const std::vector<double> fixed_weights = {
      0.15, -0.35, 0.45, 0.25,  -0.55, 0.10,  -0.20, 0.60, 0.0,
      0.0,  0.0,   0.0,  -0.40, 0.50,  -0.25, 0.35,  0.0};

  MLP mlp(2, {4, 1}, 42);
  auto params = mlp.parameters();
  assert(params.size() == fixed_weights.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    params[i].node->data = fixed_weights[i];
  }

  SGD opt(params, 0.05);
  opt.zero_grad();

  std::vector<Value> inp{Value(0.5), Value(-0.25)};
  std::vector<Value> tgt{Value(1.0)};
  Value loss = MSELoss()(mlp(inp), tgt);
  loss.backward();

  std::cout << std::setprecision(17) << "{\n"
            << "  \"expr_out\": " << expr.data() << ",\n"
            << "  \"expr_dx\": " << x.grad() << ",\n"
            << "  \"mlp_loss\": " << loss.data() << ",\n"
            << "  \"mlp_grads\": [";
  for (std::size_t i = 0; i < params.size(); ++i) {
    std::cout << params[i].grad() << (i + 1 < params.size() ? ", " : "");
  }
  std::cout << "]\n}\n";
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--verify-json") {
    return run_verify_json();
  }

  std::cout << "tinygrad-cpp gate 1 check (threads: 1)\n";
  std::cout
      << "single-threaded scalar autograd run; no background workers.\n\n";

  struct Case {
    const char *name;
    double x;
    std::function<Value(const Value &)> fn;
  };
  std::vector<Case> cases = {
      {"x*x + 2*x", 1.37,
       [](const Value &x) { return x * x + Value(2.0) * x; }},
      {"tanh(1.7*x - 0.4)", -0.85,
       [](const Value &x) { return tanh(Value(1.7) * x + Value(-0.4)); }},
      {"log(exp(x) + 1)", 0.65,
       [](const Value &x) { return log(exp(x) + Value(1.0)); }},
      {"(x*x + 1)/(x + 2)", 0.90,
       [](const Value &x) { return (x * x + Value(1.0)) / (x + Value(2.0)); }},
  };

  double max_grad_err = 0.0;
  std::cout << "grad check (central finite diff, eps=1e-6)\n";
  std::cout
      << "compares reverse-mode grad (ad) against numerical slope (fd).\n";
  for (const auto &c : cases) {
    double num_g = 0.0, ad_g = 0.0;
    double err = finite_diff_check(c.fn, c.x, 1e-6, &num_g, &ad_g);
    max_grad_err = std::max(max_grad_err, err);
    std::cout << std::left << std::setw(20) << c.name << " ad=" << std::setw(12)
              << std::setprecision(8) << ad_g << " fd=" << std::setw(12)
              << std::setprecision(8) << num_g << " err=" << std::scientific
              << std::setprecision(2) << err << std::defaultfloat << "\n";
  }
  std::cout << "max err: " << std::scientific << max_grad_err
            << std::defaultfloat << " (gate < 1e-6)\n\n";
  assert(max_grad_err < 1e-6);

  MLP probe_mlp(2, {8, 1}, 42);
  std::vector<Value> px{Value(0.4), Value(-0.7)};

  uint64_t n_before = g_nodes_created;
  uint64_t e_before = g_edges_created;
  double us_grad_on = measure_us([&]() {
    volatile double sink = probe_mlp(px)[0].data();
    (void)sink;
  });
  uint64_t grad_on_nodes = g_nodes_created - n_before;
  uint64_t grad_on_edges = g_edges_created - e_before;

  n_before = g_nodes_created;
  e_before = g_edges_created;
  double us_nograd = 0.0;
  {
    NoGradGuard guard;
    us_nograd = measure_us([&]() {
      volatile double sink = probe_mlp(px)[0].data();
      (void)sink;
    });
  }
  uint64_t nograd_nodes = g_nodes_created - n_before;
  uint64_t nograd_edges = g_edges_created - e_before;

  std::cout << "nograd check\n";
  std::cout << "nodes still wrap values, while edges drop to 0 so no backward "
               "graph is kept.\n";
  std::cout << "grad on: " << grad_on_nodes << " nodes, " << grad_on_edges
            << " edges, " << std::fixed << std::setprecision(2) << us_grad_on
            << " us\n";
  std::cout << "nograd : " << nograd_nodes << " nodes, " << nograd_edges
            << " edges, " << std::fixed << std::setprecision(2) << us_nograd
            << " us\n\n";
  assert(nograd_edges == 0);

  struct Sample {
    double x0, x1, y;
  };
  const std::vector<Sample> xor_data = {
      {0.0, 0.0, 0.0},
      {0.0, 1.0, 1.0},
      {1.0, 0.0, 1.0},
      {1.0, 1.0, 0.0},
  };

  MLP xor_mlp(2, {8, 1}, 1337);
  SGD opt(xor_mlp.parameters(), 0.15);
  MSELoss mse;

  const int epochs = 100;
  std::vector<double> step_times_us;
  step_times_us.reserve(epochs);
  double initial_loss = 0.0;
  double final_loss = 0.0;

  std::cout << "xor training (100 epochs, 4-sample batch)\n";
  std::cout << "each step runs forward, mse loss, backward, and sgd update.\n";

  auto total_t0 = Clock::now();
  for (int ep = 1; ep <= epochs; ++ep) {
    double ep_us = measure_us([&]() {
      opt.zero_grad();
      Value batch_loss(0.0);
      for (const auto &s : xor_data) {
        std::vector<Value> inp{Value(s.x0), Value(s.x1)};
        std::vector<Value> tgt{Value(s.y)};
        batch_loss = batch_loss + mse(xor_mlp(inp), tgt);
      }
      batch_loss = batch_loss / Value(static_cast<double>(xor_data.size()));
      batch_loss.backward();
      opt.step();
      final_loss = batch_loss.data();
    });
    if (ep == 1)
      initial_loss = final_loss;
    step_times_us.push_back(ep_us);

    if (ep == 1 || ep % 25 == 0 || ep == epochs) {
      std::cout << "ep " << std::setw(3) << ep << " | loss " << std::fixed
                << std::setprecision(6) << final_loss << " | "
                << std::setprecision(2) << ep_us << " us\n";
    }
  }
  double total_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - total_t0)
          .count();
  double mean_us =
      std::accumulate(step_times_us.begin(), step_times_us.end(), 0.0) /
      static_cast<double>(step_times_us.size());
  double steps_per_sec = (static_cast<double>(epochs) / total_ms) * 1000.0;

  std::cout << "\nxor summary: loss " << std::setprecision(6) << initial_loss
            << " -> " << final_loss << " in " << std::setprecision(3)
            << total_ms << " ms\n";
  std::cout << "step us: avg " << std::setprecision(2) << mean_us << ", p50 "
            << percentile(step_times_us, 0.50) << ", p95 "
            << percentile(step_times_us, 0.95) << " (~" << std::setprecision(1)
            << steps_per_sec << " steps/s)\n";

  assert(std::isfinite(final_loss) && final_loss < initial_loss);
  return 0;
}
