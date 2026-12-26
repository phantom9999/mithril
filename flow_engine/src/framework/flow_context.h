#pragma once

#include <algorithm>
#include <any>
#include <atomic>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace flow {

template <typename T>
struct is_shared_ptr_helper : public std::false_type {};

template <typename T>
struct is_shared_ptr_helper<std::shared_ptr<T>> : public std::true_type {};

template <typename T>
struct is_shared_ptr : public is_shared_ptr_helper<std::remove_cv_t<T>> {};

template <typename T>
inline constexpr bool is_shared_ptr_v = is_shared_ptr<T>::value;

class ContextKeyRegistry {
 public:
  static ContextKeyRegistry& Instance() {
    static ContextKeyRegistry registry;
    return registry;
  }

  std::size_t AllocateId() noexcept {
    return counter_.fetch_add(1, std::memory_order_relaxed);
  }

  std::size_t Size() const noexcept {
    return counter_.load(std::memory_order_relaxed);
  }

 private:
  ContextKeyRegistry() = default;
  std::atomic<std::size_t> counter_{0};
};

template <typename T>
class ContextKey {
 public:
  using ValueType = T;

  ContextKey() : id_(ContextKeyRegistry::Instance().AllocateId()) {}

  std::size_t id() const noexcept {
    return id_;
  }

 private:
  std::size_t id_;
};

class FlowContext {
 public:
  explicit FlowContext(std::size_t size = 0)
      : slots_(std::max(size, ContextKeyRegistry::Instance().Size())) {}

  // Type-safe ContextKey API. Slots are pre-sized in the constructor and never
  // resized, so concurrent writes to distinct DAG slots are race-free under
  // dependency edge happens-before ordering.
  template <typename T>
  bool Put(const ContextKey<T>& key, T value) {
    if (key.id() >= slots_.size()) {
      return false;
    }
    slots_[key.id()].template emplace<T>(std::move(value));
    return true;
  }

  template <typename T>
  const T* Get(const ContextKey<T>& key) const noexcept {
    if (key.id() >= slots_.size()) {
      return nullptr;
    }
    return std::any_cast<T>(&slots_[key.id()]);
  }

  template <typename T>
  T* GetMutable(const ContextKey<T>& key) noexcept {
    if (key.id() >= slots_.size()) {
      return nullptr;
    }
    return std::any_cast<T>(&slots_[key.id()]);
  }

  template <typename T>
  bool Has(const ContextKey<T>& key) const noexcept {
    return key.id() < slots_.size() && slots_[key.id()].has_value();
  }

  // Index-based pointer/shared_ptr API preserved for backward compatibility.
  template <typename Type>
  bool Put(std::size_t index, Type data) {
    static_assert(is_shared_ptr_v<Type> || std::is_pointer_v<Type>,
                  "type must be raw pointer or shared_ptr");
    if (index >= slots_.size()) {
      return false;
    }
    slots_[index].template emplace<std::decay_t<Type>>(std::move(data));
    return true;
  }

  template <typename Type>
  Type Get(std::size_t index) const noexcept {
    static_assert(is_shared_ptr_v<Type> || std::is_pointer_v<Type>,
                  "type must be raw pointer or shared_ptr");
    if (index >= slots_.size()) {
      return nullptr;
    }
    const auto* value = std::any_cast<std::decay_t<Type>>(&slots_[index]);
    if (value == nullptr) {
      return nullptr;
    }
    return *value;
  }

  bool Has(std::size_t index) const noexcept {
    return index < slots_.size() && slots_[index].has_value();
  }

  std::size_t Size() const noexcept {
    return slots_.size();
  }

 private:
  std::vector<std::any> slots_;
};

using FlowContextPtr = std::shared_ptr<FlowContext>;

}  // namespace flow
