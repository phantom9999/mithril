#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace feature::common {

// Deterministic MurmurHash64A (endian-safe byte reads, no UB).
uint64_t MurmurHash64A(const void* data, size_t len, uint64_t seed = 0);

inline uint64_t MurmurHash64A(std::string_view sv, uint64_t seed = 0) {
  return MurmurHash64A(sv.data(), sv.size(), seed);
}

// Maps key into [id_offset, id_offset + num_buckets).
// If num_buckets == 0, returns the raw hash + id_offset.
uint64_t HashToBucket(std::string_view key,
                      uint64_t num_buckets,
                      uint64_t seed = 0,
                      uint64_t id_offset = 0);

// Combines a token with an optional prefix ("prefix:token") and hashes it.
uint64_t HashToken(std::string_view prefix,
                   std::string_view token,
                   uint64_t num_buckets,
                   uint64_t seed = 0,
                   uint64_t id_offset = 0);

}  // namespace feature::common
