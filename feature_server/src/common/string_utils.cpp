#include "common/string_utils.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <errno.h>
#include <limits>

namespace feature::common {

std::string_view Trim(std::string_view sv) {
  size_t begin = 0;
  while (begin < sv.size() &&
         std::isspace(static_cast<unsigned char>(sv[begin])) != 0) {
    ++begin;
  }
  size_t end = sv.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(sv[end - 1])) != 0) {
    --end;
  }
  return sv.substr(begin, end - begin);
}

std::vector<std::string> SplitString(std::string_view sv,
                                     std::string_view delimiter,
                                     bool skip_empty) {
  std::vector<std::string> parts;
  if (sv.empty()) {
    return parts;
  }
  if (delimiter.empty()) {
    std::string_view t = Trim(sv);
    if (!skip_empty || !t.empty()) {
      parts.emplace_back(t);
    }
    return parts;
  }

  size_t pos = 0;
  while (pos <= sv.size()) {
    const size_t found = sv.find(delimiter, pos);
    const size_t len =
        (found == std::string_view::npos) ? (sv.size() - pos) : (found - pos);
    std::string_view token = Trim(sv.substr(pos, len));
    if (!skip_empty || !token.empty()) {
      parts.emplace_back(token);
    }
    if (found == std::string_view::npos) {
      break;
    }
    pos = found + delimiter.size();
  }
  return parts;
}

bool ParseDouble(std::string_view sv, double* out) {
  if (out == nullptr) {
    return false;
  }
  sv = Trim(sv);
  if (sv.empty()) {
    return false;
  }
  std::string tmp(sv);
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(tmp.c_str(), &end);
  if (errno == ERANGE || end != tmp.c_str() + tmp.size()) {
    return false;
  }
  *out = v;
  return true;
}

bool ParseInt64(std::string_view sv, int64_t* out) {
  if (out == nullptr) {
    return false;
  }
  sv = Trim(sv);
  if (sv.empty()) {
    return false;
  }
  std::string tmp(sv);
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno == ERANGE || end != tmp.c_str() + tmp.size()) {
    return false;
  }
  *out = static_cast<int64_t>(v);
  return true;
}

std::string FormatDoubleCanonical(double value) {
  if (std::isnan(value)) {
    return "nan";
  }
  if (std::isinf(value)) {
    return value > 0 ? "inf" : "-inf";
  }
  if (value == 0.0) {
    return "0";
  }
  double rounded = std::trunc(value);
  if (rounded == value &&
      std::fabs(value) <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
    return std::to_string(static_cast<int64_t>(rounded));
  }
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "%.10g", value);
  if (n <= 0) {
    return "0";
  }
  return std::string(buf, static_cast<size_t>(n));
}

}  // namespace feature::common
