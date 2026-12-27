#pragma once

#include <cstdint>

namespace feature::common {

// IEEE-754 float32 -> binary16 (FP16) with round-to-nearest-even.
uint16_t FloatToFp16(float value);

// IEEE-754 float32 -> bfloat16 (BF16) with round-to-nearest-even.
uint16_t FloatToBf16(float value);

// Convenience inverse conversions (primarily for unit tests).
float Fp16ToFloat(uint16_t bits);
float Bf16ToFloat(uint16_t bits);

}  // namespace feature::common
