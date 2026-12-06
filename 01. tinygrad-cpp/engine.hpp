#pragma once
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

inline thread_local bool g_grad_enabled = true;
inline thread_local uint64_t g_nodes_created = 0;
inline thread_local uint64_t g_edges_created = 0;

struct ValueNode {
  double data = 0.0;
  double grad = 0.0;
  bool requires_grad = true;

  std::vector<std::shared_ptr<ValueNode>> prev;
  std::function<void()> backward_fn = []() {};
  std::string op;

  explicit ValueNode(double data, bool requires_grad = true,
                     std::string op = "")
      : data(data), requires_grad(requires_grad), op(std::move(op)) {
    ++g_nodes_created;
  }
};

using NodePtr = std::shared_ptr<ValueNode>;

struct NoGradGuard {
  bool prev_state;
  NoGradGuard() : prev_state(g_grad_enabled) { g_grad_enabled = false; }
  ~NoGradGuard() { g_grad_enabled = prev_state; }
  NoGradGuard(const NoGradGuard &) = delete;
  NoGradGuard &operator=(const NoGradGuard &) = delete;
};

class Value {
public:
  NodePtr node;
  Value(double data = 0.0, bool requires_grad = true)
      : node(std::make_shared<ValueNode>(data,
                                         requires_grad && g_grad_enabled)) {}

  explicit Value(NodePtr n) : node(std::move(n)) {}

  double data() const {
    if (!node)
      throw std::runtime_error("Value: null node in data()");
    return node->data;
  }
  double grad() const {
    if (!node)
      throw std::runtime_error("Value: null node in grad()");
    return node->grad;
  }
  bool requires_grad() const { return node && node->requires_grad; }
  void zero_grad() {
    if (node)
      node->grad = 0.0;
  }
  void backward() {
    if (!node || !node->requires_grad)
      return;
    std::vector<ValueNode *> topo;
    std::unordered_set<ValueNode *> visited;
    std::function<void(ValueNode *)> build_topo = [&](ValueNode *v) {
      if (!v || visited.count(v))
        return;
      visited.insert(v);
      for (const auto &parent : v->prev) {
        build_topo(parent.get());
      }
      topo.push_back(v);
    };
    build_topo(node.get());
    node->grad = 1.0;
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
      if ((*it)->requires_grad)
        (*it)->backward_fn();
    }
  }
};
inline Value operator+(const Value &a, const Value &b) {
  bool req = g_grad_enabled && (a.requires_grad() || b.requires_grad());
  auto out = std::make_shared<ValueNode>(a.data() + b.data(), req, "+");
  if (req) {
    out->prev = {a.node, b.node};
    g_edges_created += 2;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, b_n = b.node, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += out_p->grad;
      if (b_n && b_n->requires_grad)
        b_n->grad += out_p->grad;
    };
  }
  return Value(out);
}

inline Value operator-(const Value &a, const Value &b) {
  bool req = g_grad_enabled && (a.requires_grad() || b.requires_grad());
  auto out = std::make_shared<ValueNode>(a.data() - b.data(), req, "-");
  if (req) {
    out->prev = {a.node, b.node};
    g_edges_created += 2;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, b_n = b.node, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += out_p->grad;
      if (b_n && b_n->requires_grad)
        b_n->grad -= out_p->grad;
    };
  }
  return Value(out);
}

inline Value operator-(const Value &a) {
  bool req = g_grad_enabled && a.requires_grad();
  auto out = std::make_shared<ValueNode>(-a.data(), req, "neg");
  if (req) {
    out->prev = {a.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad -= out_p->grad;
    };
  }
  return Value(out);
}

inline Value operator*(const Value &a, const Value &b) {
  bool req = g_grad_enabled && (a.requires_grad() || b.requires_grad());
  double a_val = a.data();
  double b_val = b.data();
  auto out = std::make_shared<ValueNode>(a_val * b_val, req, "*");
  if (req) {
    out->prev = {a.node, b.node};
    g_edges_created += 2;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, b_n = b.node, a_val, b_val, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += b_val * out_p->grad;
      if (b_n && b_n->requires_grad)
        b_n->grad += a_val * out_p->grad;
    };
  }
  return Value(out);
}

inline Value operator/(const Value &a, const Value &b) {
  double a_val = a.data();
  double b_val = b.data();
  if (b_val == 0.0)
    throw std::runtime_error("Value: division by zero");
  bool req = g_grad_enabled && (a.requires_grad() || b.requires_grad());
  auto out = std::make_shared<ValueNode>(a_val / b_val, req, "/");
  if (req) {
    out->prev = {a.node, b.node};
    g_edges_created += 2;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, b_n = b.node, a_val, b_val, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += out_p->grad / b_val;
      if (b_n && b_n->requires_grad)
        b_n->grad += -out_p->grad * a_val / (b_val * b_val);
    };
  }
  return Value(out);
}

inline Value pow(const Value &a, double b) {
  double a_val = a.data();
  bool req = g_grad_enabled && a.requires_grad();
  auto out = std::make_shared<ValueNode>(std::pow(a_val, b), req, "**");
  if (req) {
    out->prev = {a.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, a_val, b, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += b * std::pow(a_val, b - 1.0) * out_p->grad;
    };
  }
  return Value(out);
}

inline Value exp(const Value &a) {
  double t = std::exp(a.data());
  bool req = g_grad_enabled && a.requires_grad();
  auto out = std::make_shared<ValueNode>(t, req, "exp");
  if (req) {
    out->prev = {a.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [a_n = a.node, t, out_p]() {
      if (a_n && a_n->requires_grad)
        a_n->grad += t * out_p->grad;
    };
  }
  return Value(out);
}

inline Value log(const Value &x) {
  double x_val = x.data();
  if (x_val <= 0.0)
    throw std::domain_error("Value: log domain error (x <= 0)");
  bool req = g_grad_enabled && x.requires_grad();
  auto out = std::make_shared<ValueNode>(std::log(x_val), req, "log");
  if (req) {
    out->prev = {x.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [x_n = x.node, x_val, out_p]() {
      if (x_n && x_n->requires_grad)
        x_n->grad += (1.0 / x_val) * out_p->grad;
    };
  }
  return Value(out);
}

inline Value tanh(const Value &x) {
  double t = std::tanh(x.data());
  bool req = g_grad_enabled && x.requires_grad();
  auto out = std::make_shared<ValueNode>(t, req, "tanh");
  if (req) {
    out->prev = {x.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [x_n = x.node, t, out_p]() {
      if (x_n && x_n->requires_grad)
        x_n->grad += (1.0 - t * t) * out_p->grad;
    };
  }
  return Value(out);
}

inline Value relu(const Value &x) {
  double x_val = x.data();
  bool req = g_grad_enabled && x.requires_grad();
  auto out = std::make_shared<ValueNode>(x_val > 0.0 ? x_val : 0.0, req, "relu");
  if (req) {
    out->prev = {x.node};
    g_edges_created += 1;
    ValueNode *out_p = out.get();
    out->backward_fn = [x_n = x.node, x_val, out_p]() {
      if (x_n && x_n->requires_grad)
        x_n->grad += (x_val > 0.0 ? out_p->grad : 0.0);
    };
  }
  return Value(out);
}