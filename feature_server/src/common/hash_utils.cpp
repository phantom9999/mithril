#include "common/hash_utils.h"

#include <cstring>

namespace feature::common {

uint64_t MurmurHash64A(const void* data, size_t len, uint64_t seed) {
  constexpr uint64_t kMul = 0xc6a4a7935bd1e995ULL;
  constexpr int kShift = 47;

  uint64_t h = seed ^ (static_cast<uint64_t>(len) * kMul);
  const auto* bytes = static_cast<const uint8_t*>(data);
  const size_t nblocks = len / 8;

  for (size_t i = 0; i < nblocks; ++i) {
    uint64_t k = 0;
    std::memcpy(&k, bytes + i * 8, sizeof(k));
    k *= kMul;
    k ^= k >> kShift;
    k *= kMul;

    h ^= k;
    h *= kMul;
  }

  const uint8_t* tail = bytes + nblocks * 8;
  switch (len & 7U) {
    case 7:
      h ^= static_cast<uint64_t>(tail[6]) << 48U;
      [[fallthrough]];
    case 6:
      h ^= static_cast<uint64_t>(tail[5]) << 40U;
      [[fallthrough]];
    case 5:
      h ^= static_cast<uint64_t>(tail[4]) << 32U;
      [[fallthrough]];
    case 4:
      h ^= static_cast<uint64_t>(tail[3]) << 24U;
      [[fallthrough]];
    case 3:
      h ^= static_cast<uint64_t>(tail[2]) << 16U;
      [[fallthrough]];
    case 2:
      h ^= static_cast<uint64_t>(tail[1]) << 8U;
      [[fallthrough]];
    case 1:
      h ^= static_cast<uint64_t>(tail[0]);
      h *= kMul;
      break;
    default:
      break;
  }

  h ^= h >> kShift;
  h *= kMul;
  h ^= h >> kShift;
  return h;
}

uint64_t HashToBucket(std::string_view key,
                      uint64_t num_buckets,
                      uint64_t seed,
                      uint64_t id_offset) {
  const uint64_t h = MurmurHash64A(key, seed);
  if (num_buckets == 0) {
    return h + id_offset;
  }
  return id_offset + (h % num_buckets);
}

uint64_t HashToken(std::string_view prefix,
                   std::string_view token,
                   uint64_t num_buckets,
                   uint64_t seed,
                   uint64_t id_offset) {
  if (prefix.empty()) {
    return HashToBucket(token, num_buckets, seed, id_offset);
  }
  std::string combined;
  combined.reserve(prefix.size() + 1 + token.size());
  combined.append(prefix);
  combined.push_back(':');
  combined.append(token);
  return HashToBucket(combined, num_buckets, seed, id_offset);
}

}  // namespace feature::common
