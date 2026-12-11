#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

template <typename T> class Tensor {
public:
  using Buffer = std::shared_ptr<std::vector<T>>;

  std::vector<std::size_t> shape;
  std::vector<std::size_t> strides;
  std::size_t offset = 0;

  Tensor() = default;

  explicit Tensor(std::vector<std::size_t> shape_in, T init_val = T{})
      : shape(std::move(shape_in)), offset(0) {
    strides = compute_strides(shape);
    std::size_t total = numel();
    data_ = std::make_shared<std::vector<T>>(total, init_val);
  }

  Tensor(Buffer buf, std::vector<std::size_t> shape_in,
         std::vector<std::size_t> strides_in, std::size_t offset_in = 0)
      : shape(std::move(shape_in)), strides(std::move(strides_in)),
        offset(offset_in), data_(std::move(buf)) {
    if (shape.size() != strides.size()) {
      throw std::invalid_argument("Tensor shape and strides rank mismatch");
    }
  }

  static std::vector<std::size_t>
  compute_strides(const std::vector<std::size_t> &dims) {
    std::vector<std::size_t> out(dims.size(), 1);
    for (std::size_t i = dims.size(); i > 1; --i) {
      out[i - 2] = out[i - 1] * dims[i - 1];
    }
    return out;
  }

  std::size_t numel() const {
    if (shape.empty())
      return 0;
    std::size_t n = 1;
    for (std::size_t d : shape) {
      n *= d;
    }
    return n;
  }

  bool is_contiguous() const {
    if (shape.empty())
      return true;
    std::size_t expected = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
      std::size_t idx = i - 1;
      if (shape[idx] > 1 && strides[idx] != expected) {
        return false;
      }
      expected *= shape[idx];
    }
    return true;
  }

  std::size_t linear_index(const std::vector<std::size_t> &indices) const {
    if (indices.size() != shape.size()) {
      throw std::invalid_argument("Tensor index rank mismatch");
    }
    std::size_t idx = offset;
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (indices[i] >= shape[i]) {
        throw std::out_of_range("Tensor index out of bounds");
      }
      idx += indices[i] * strides[i];
    }
    return idx;
  }

  T &at(const std::vector<std::size_t> &indices) {
    return (*data_)[linear_index(indices)];
  }

  const T &at(const std::vector<std::size_t> &indices) const {
    return (*data_)[linear_index(indices)];
  }

  T *raw_data() { return data_ ? data_->data() : nullptr; }
  const T *raw_data() const { return data_ ? data_->data() : nullptr; }
  const Buffer &buffer() const { return data_; }

  Tensor<T> view(const std::vector<std::size_t> &new_shape) const {
    if (!is_contiguous()) {
      throw std::runtime_error("view() requires a contiguous tensor");
    }
    std::size_t new_n = 1;
    for (std::size_t d : new_shape) {
      new_n *= d;
    }
    if (new_n != numel()) {
      throw std::invalid_argument("view() element count mismatch");
    }
    return Tensor<T>(data_, new_shape, compute_strides(new_shape), offset);
  }

  Tensor<T> slice(std::size_t dim, std::size_t start, std::size_t end) const {
    if (dim >= shape.size()) {
      throw std::out_of_range("slice() dimension out of range");
    }
    if (start > end || end > shape[dim]) {
      throw std::out_of_range("slice() range out of bounds");
    }
    std::vector<std::size_t> new_shape = shape;
    new_shape[dim] = end - start;
    std::size_t new_offset = offset + start * strides[dim];
    return Tensor<T>(data_, std::move(new_shape), strides, new_offset);
  }

private:
  Buffer data_;
};

struct QuantizedWeightINT8 {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::vector<int8_t> qdata; // row-major [rows, cols]
  std::vector<float> scales; // per output column [cols]
};

inline QuantizedWeightINT8 quantize_per_channel_int8(const Tensor<float> &w) {
  if (w.shape.size() != 2 || !w.is_contiguous()) {
    throw std::invalid_argument(
        "quantize_per_channel_int8 expects contiguous 2D tensor");
  }
  const std::size_t rows = w.shape[0];
  const std::size_t cols = w.shape[1];
  const float *src = w.raw_data() + w.offset;

  QuantizedWeightINT8 qw;
  qw.rows = rows;
  qw.cols = cols;
  qw.qdata.resize(rows * cols);
  qw.scales.resize(cols, 1.0f / 127.0f);

  for (std::size_t c = 0; c < cols; ++c) {
    float max_abs = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) {
      float v = std::abs(src[r * cols + c]);
      if (v > max_abs) {
        max_abs = v;
      }
    }
    float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : (1.0f / 127.0f);
    float inv_scale = 1.0f / scale;
    qw.scales[c] = scale;

    for (std::size_t r = 0; r < rows; ++r) {
      float scaled = std::round(src[r * cols + c] * inv_scale);
      if (scaled > 127.0f)
        scaled = 127.0f;
      if (scaled < -128.0f)
        scaled = -128.0f;
      qw.qdata[r * cols + c] = static_cast<int8_t>(scaled);
    }
  }
  return qw;
}

inline Tensor<float>
dequantize_per_channel_int8(const QuantizedWeightINT8 &qw) {
  Tensor<float> out({qw.rows, qw.cols}, 0.0f);
  float *dst = out.raw_data();
  for (std::size_t r = 0; r < qw.rows; ++r) {
    for (std::size_t c = 0; c < qw.cols; ++c) {
      dst[r * qw.cols + c] =
          static_cast<float>(qw.qdata[r * qw.cols + c]) * qw.scales[c];
    }
  }
  return out;
}

inline void matmul_ijk_fp32(const Tensor<float> &a, const Tensor<float> &b,
                            Tensor<float> &c) {
  if (a.shape.size() != 2 || b.shape.size() != 2 || c.shape.size() != 2) {
    throw std::invalid_argument("matmul_ijk_fp32 requires 2D tensors");
  }
  const std::size_t m = a.shape[0];
  const std::size_t k_dim = a.shape[1];
  const std::size_t n = b.shape[1];
  if (b.shape[0] != k_dim || c.shape[0] != m || c.shape[1] != n) {
    throw std::invalid_argument("matmul_ijk_fp32 shape mismatch");
  }

  const float *ap = a.raw_data() + a.offset;
  const float *bp = b.raw_data() + b.offset;
  float *cp = c.raw_data() + c.offset;

  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < k_dim; ++k) {
        acc += ap[i * a.strides[0] + k * a.strides[1]] *
               bp[k * b.strides[0] + j * b.strides[1]];
      }
      cp[i * c.strides[0] + j * c.strides[1]] = acc;
    }
  }
}

template <std::size_t TILE = 64>
inline void matmul_tiled_ikj_fp32(const Tensor<float> &a,
                                  const Tensor<float> &b, Tensor<float> &c) {
  if (a.shape.size() != 2 || b.shape.size() != 2 || c.shape.size() != 2) {
    throw std::invalid_argument("matmul_tiled_ikj_fp32 requires 2D tensors");
  }
  const std::size_t m = a.shape[0];
  const std::size_t k_dim = a.shape[1];
  const std::size_t n = b.shape[1];
  if (b.shape[0] != k_dim || c.shape[0] != m || c.shape[1] != n) {
    throw std::invalid_argument("matmul_tiled_ikj_fp32 shape mismatch");
  }

  const float *ap = a.raw_data() + a.offset;
  const float *bp = b.raw_data() + b.offset;
  float *cp = c.raw_data() + c.offset;

  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      cp[i * c.strides[0] + j * c.strides[1]] = 0.0f;
    }
  }

  for (std::size_t i0 = 0; i0 < m; i0 += TILE) {
    std::size_t i_max = std::min(i0 + TILE, m);
    for (std::size_t k0 = 0; k0 < k_dim; k0 += TILE) {
      std::size_t k_max = std::min(k0 + TILE, k_dim);
      for (std::size_t j0 = 0; j0 < n; j0 += TILE) {
        std::size_t j_max = std::min(j0 + TILE, n);
        for (std::size_t i = i0; i < i_max; ++i) {
          for (std::size_t k = k0; k < k_max; ++k) {
            float a_ik = ap[i * a.strides[0] + k * a.strides[1]];
            for (std::size_t j = j0; j < j_max; ++j) {
              cp[i * c.strides[0] + j * c.strides[1]] +=
                  a_ik * bp[k * b.strides[0] + j * b.strides[1]];
            }
          }
        }
      }
    }
  }
}

inline void matmul_int8_fp32(const Tensor<float> &a,
                             const QuantizedWeightINT8 &w_q, Tensor<float> &c) {
  if (a.shape.size() != 2 || c.shape.size() != 2) {
    throw std::invalid_argument("matmul_int8_fp32 requires 2D tensors");
  }
  const std::size_t m = a.shape[0];
  const std::size_t k_dim = a.shape[1];
  const std::size_t n = w_q.cols;
  if (w_q.rows != k_dim || c.shape[0] != m || c.shape[1] != n) {
    throw std::invalid_argument("matmul_int8_fp32 shape mismatch");
  }

  const float *ap = a.raw_data() + a.offset;
  float *cp = c.raw_data() + c.offset;
  const int8_t *qp = w_q.qdata.data();
  const float *scales = w_q.scales.data();

  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < k_dim; ++k) {
        acc += ap[i * a.strides[0] + k * a.strides[1]] *
               static_cast<float>(qp[k * n + j]);
      }
      cp[i * c.strides[0] + j * c.strides[1]] = acc * scales[j];
    }
  }
}

class KVCache {
public:
  std::size_t max_seq_len;
  std::size_t head_dim;
  std::size_t head = 0;
  std::size_t size = 0;
  std::vector<float> k_buf;
  std::vector<float> v_buf;

  KVCache(std::size_t max_seq_len_in, std::size_t head_dim_in)
      : max_seq_len(max_seq_len_in), head_dim(head_dim_in), head(0), size(0),
        k_buf(max_seq_len_in * head_dim_in, 0.0f),
        v_buf(max_seq_len_in * head_dim_in, 0.0f) {}

  void clear() {
    head = 0;
    size = 0;
    std::fill(k_buf.begin(), k_buf.end(), 0.0f);
    std::fill(v_buf.begin(), v_buf.end(), 0.0f);
  }

  void append(const float *k_vec, const float *v_vec) {
    if (max_seq_len == 0)
      return;
    std::size_t slot = head % max_seq_len;
    std::copy_n(k_vec, head_dim, k_buf.data() + slot * head_dim);
    std::copy_n(v_vec, head_dim, v_buf.data() + slot * head_dim);
    head = (head + 1) % max_seq_len;
    if (size < max_seq_len) {
      ++size;
    }
  }

  void get_chronological(std::vector<float> &out_k,
                         std::vector<float> &out_v) const {
    out_k.resize(size * head_dim);
    out_v.resize(size * head_dim);
    if (size == 0)
      return;

    std::size_t oldest = (size < max_seq_len) ? 0 : head;
    for (std::size_t i = 0; i < size; ++i) {
      std::size_t slot = (oldest + i) % max_seq_len;
      std::copy_n(k_buf.data() + slot * head_dim, head_dim,
                  out_k.data() + i * head_dim);
      std::copy_n(v_buf.data() + slot * head_dim, head_dim,
                  out_v.data() + i * head_dim);
    }
  }
};