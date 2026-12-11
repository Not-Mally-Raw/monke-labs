#pragma once
#include "engine.hpp"
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

class Neuron {
public:
  std::vector<Value> w;
  Value b;
  bool nonlin;

  Neuron(std::size_t nin, std::mt19937 &rng, bool nonlin = true)
      : b(0.0), nonlin(nonlin) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    w.reserve(nin);
    for (std::size_t i = 0; i < nin; i++) {
      w.emplace_back(dist(rng));
    }
  }
  Value operator()(const std::vector<Value> &x) const {
    if (x.size() != w.size()) {
      throw std::invalid_argument(
          "Neuron input size does not match weight count");
    }
    Value act = b;
    for (std::size_t i = 0; i < w.size(); i++) {
      act = act + w[i] * x[i];
    }
    return nonlin ? tanh(act) : act;
  }

  std::vector<Value> parameters() const {
    std::vector<Value> params;
    params.reserve(w.size() + 1);
    params.insert(params.end(), w.begin(), w.end());
    params.push_back(b);
    return params;
  }
};
class Layer {
public:
  std::vector<Neuron> neurons;
  Layer(std::size_t nin, std::size_t nout, std::mt19937 &rng,
        bool nonlin = true) {
    neurons.reserve(nout);
    for (std::size_t i = 0; i < nout; i++) {
      neurons.emplace_back(nin, rng, nonlin);
    }
  }
  std::vector<Value> operator()(const std::vector<Value> &x) const {
    std::vector<Value> out;
    out.reserve(neurons.size());
    for (const auto &neuron : neurons) {
      out.push_back(neuron(x));
    }
    return out;
  }

  std::vector<Value> parameters() const {
    std::vector<Value> params;
    for (const auto &neuron : neurons) {
      auto p = neuron.parameters();
      params.insert(params.end(), p.begin(), p.end());
    }
    return params;
  }
};
class MLP {
public:
  std::vector<Layer> layers;

  MLP(std::size_t nin, const std::vector<int> &nouts, uint32_t seed = 42) {
    if (nouts.empty()) {
      throw std::invalid_argument("MLP nouts must not be empty");
    }
    std::mt19937 rng(seed);
    layers.reserve(nouts.size());
    for (std::size_t i = 0; i < nouts.size(); ++i) {
      std::size_t in_dim =
          (i == 0) ? nin : static_cast<std::size_t>(nouts[i - 1]);
      std::size_t out_dim = static_cast<std::size_t>(nouts[i]);
      bool layer_nonlin = (i != nouts.size() - 1);
      layers.emplace_back(in_dim, out_dim, rng, layer_nonlin);
    }
  }

  std::vector<Value> operator()(std::vector<Value> x) const {
    for (const auto &layer : layers) {
      x = layer(x);
    }
    return x;
  }

  std::vector<Value> parameters() const {
    std::vector<Value> params;
    for (const auto &layer : layers) {
      auto p = layer.parameters();
      params.insert(params.end(), p.begin(), p.end());
    }
    return params;
  }
};
class MSELoss {
public:
  Value operator()(const std::vector<Value> &preds,
                   const std::vector<Value> &targets) const {
    if (preds.empty() || preds.size() != targets.size()) {
      throw std::invalid_argument(
          "MSELoss needs non-empty preds + targets of equal size.");
    }
    Value total(0.0);
    for (std::size_t i = 0; i < preds.size(); i++) {
      Value df = (preds[i] - targets[i]);
      total = total + (df * df);
    }
    return total / Value(preds.size());
  }
};
class BCEWithLogitsLoss {
public:
  Value operator()(const std::vector<Value> &logits,
                   const std::vector<Value> &targets) const {
    if (logits.empty() || logits.size() != targets.size()) {
      throw std::invalid_argument(
          "BCE W/ Logits Loss needs non-empty logits + targets of equal size");
    }

    Value total(0.0);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const Value &z = logits[i];
      const Value &y = targets[i];

      Value max_z_0 = relu(z);
      double abs_z_val = (z.data() >= 0.0) ? z.data() : -z.data();
      Value neg_abs_z(-abs_z_val);
      Value log_term = log(Value(1.0) + exp(neg_abs_z));

      Value elem_loss = max_z_0 - (z * y) + log_term;
      total = total + elem_loss;
    }

    return total / Value(static_cast<double>(logits.size()));
  }
};

class SGD {
public:
  std::vector<Value> params;
  double lr;

  SGD(std::vector<Value> params, double lr = 0.01)
      : params(std::move(params)), lr(lr) {
    if (lr <= 0.0) {
      throw std::invalid_argument("SGD learning rate must be positive");
    }
  }
  void zero_grad() {
    for (auto &p : params) {
      if (p.node) {
        p.node->grad = 0.0;
      }
    }
  }
  void step() {
    NoGradGuard guard;
    for (auto &p : params) {
      if (p.node && p.node->requires_grad) {
        p.node->data -= lr * p.node->grad;
      }
    }
  }
};