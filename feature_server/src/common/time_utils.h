#pragma once

#include <chrono>
#include <cstdint>

namespace feature::common {

inline uint64_t NowMicros() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch())
          .count());
}

inline int64_t NowMillis() {
  using namespace std::chrono;
  return static_cast<int64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch())
          .count());
}

class ScopedTimer {
 public:
  explicit ScopedTimer(uint64_t* out_micros)
      : start_us_(NowMicros()), out_micros_(out_micros) {}

  ~ScopedTimer() {
    if (out_micros_ != nullptr) {
      *out_micros_ = NowMicros() - start_us_;
    }
  }

  uint64_t ElapsedMicros() const { return NowMicros() - start_us_; }

  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  uint64_t start_us_;
  uint64_t* out_micros_;
};

}  // namespace feature::common
