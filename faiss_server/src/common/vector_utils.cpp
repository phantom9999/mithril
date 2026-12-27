#include "common/vector_utils.h"

#include <cmath>

void NormalizeL2(float* vecs, size_t count, size_t dim) {
  if (vecs == nullptr || count == 0 || dim == 0) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    float* row = vecs + i * dim;
    double norm_sq = 0.0;
    for (size_t j = 0; j < dim; ++j) {
      double v = static_cast<double>(row[j]);
      norm_sq += v * v;
    }
    if (norm_sq > 1e-24) {
      float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
      for (size_t j = 0; j < dim; ++j) {
        row[j] *= inv_norm;
      }
    }
  }
}
