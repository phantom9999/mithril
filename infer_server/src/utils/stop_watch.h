#pragma once

#include <cstdint>

#include <absl/time/time.h>

namespace torch::serving {

class StopWatch {
 public:
  StopWatch();

  void Reset();

  int64_t Elapsed() const;

  int64_t Current() const;

  static int64_t NowMicros();

 private:
  absl::Time check_point_;
};

}
