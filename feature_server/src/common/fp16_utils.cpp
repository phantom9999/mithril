#include "common/fp16_utils.h"

#include <cstring>

namespace feature::common {

uint16_t FloatToFp16(float value) {
  uint32_t f = 0;
  std::memcpy(&f, &value, sizeof(f));

  const uint16_t sign = static_cast<uint16_t>((f >> 16U) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((f >> 23U) & 0xffU) - 127 + 15;
  uint32_t mant = f & 0x007fffffU;

  if (((f >> 23U) & 0xffU) == 0xffU) {
    // Inf or NaN
    if (mant != 0) {
      // Preserve quiet NaN payload bit.
      uint16_t nan_mant = static_cast<uint16_t>(mant >> 13U);
      if (nan_mant == 0) {
        nan_mant = 1U;
      }
      return static_cast<uint16_t>(sign | 0x7c00U | nan_mant | 0x0200U);
    }
    return static_cast<uint16_t>(sign | 0x7c00U);
  }

  if (exp <= 0) {
    if (exp < -10) {
      // Too small even for subnormal -> signed zero.
      return sign;
    }
    // Subnormal: restore implicit leading 1.
    mant |= 0x00800000U;
    const int32_t shift = 14 - exp;  // in [14, 24]
    const uint32_t round_bit = 1U << (shift - 1);
    const uint32_t sticky_mask = round_bit - 1U;
    uint32_t sub = mant >> shift;
    const uint32_t rem = mant & (round_bit | sticky_mask);
    // Round to nearest even.
    if (rem > round_bit || (rem == round_bit && (sub & 1U) != 0U)) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | sub);
  }

  if (exp >= 31) {
    // Overflow -> signed Inf.
    return static_cast<uint16_t>(sign | 0x7c00U);
  }

  // Normal number: round to nearest even (shift 13 bits).
  const uint32_t round_add = 0x00000fffU + ((mant >> 13U) & 1U);
  mant += round_add;
  int32_t final_exp = exp;
  if ((mant & 0x00800000U) != 0U) {
    mant = 0;
    ++final_exp;
    if (final_exp >= 31) {
      return static_cast<uint16_t>(sign | 0x7c00U);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(final_exp) << 10U) |
                               (mant >> 13U));
}

uint16_t FloatToBf16(float value) {
  uint32_t f = 0;
  std::memcpy(&f, &value, sizeof(f));

  const uint32_t abs_exp = f & 0x7f800000U;
  const uint32_t mant = f & 0x007fffffU;
  if (abs_exp == 0x7f800000U && mant != 0U) {
    // NaN: keep quiet NaN bit.
    return static_cast<uint16_t>((f >> 16U) | 0x0040U);
  }

  // Round to nearest even on the lower 16 bits.
  const uint32_t lsb = (f >> 16U) & 1U;
  const uint32_t rounding_bias = 0x00007fffU + lsb;
  return static_cast<uint16_t>((f + rounding_bias) >> 16U);
}

float Fp16ToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
  uint32_t exp = (bits >> 10U) & 0x1fU;
  uint32_t mant = bits & 0x03ffU;
  uint32_t f = 0;

  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      // Subnormal -> normalize.
      exp = 1;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1U;
        --exp;
      }
      mant &= 0x03ffU;
      f = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
  } else if (exp == 0x1fU) {
    f = sign | 0x7f800000U | (mant << 13U);
  } else {
    f = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
  }

  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

float Bf16ToFloat(uint16_t bits) {
  const uint32_t f = static_cast<uint32_t>(bits) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

}  // namespace feature::common
