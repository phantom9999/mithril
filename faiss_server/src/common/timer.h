#pragma once

#include <chrono>
#include <cstdint>

class Timer {
 public:
  Timer();
  uint64_t UsCost() const;
  uint64_t MsCost() const;

 private:
  const std::chrono::time_point<std::chrono::steady_clock> start_;
};
