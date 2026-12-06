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