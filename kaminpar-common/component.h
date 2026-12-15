/**
 * @file kaminpar-common/component.h
 * @brief Provides catalog factories and lookups by component ID, name or alias.
 */
#pragma once

#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace kaminpar::shm::selection {
struct FactoryAccess;
}

namespace kaminpar::dist::selection {
struct FactoryAccess;
}

namespace kaminpar::component {

// Catalogs expose metadata to all callers. Only the selectors can invoke a factory.
template <typename Worker, typename... Args> class Factory {
  using Callback = std::unique_ptr<Worker> (*)(Args...);

public:
  template <typename F>
    requires std::is_convertible_v<F, Callback>
  constexpr Factory(F create) : _create(create) {}

private:
  friend struct shm::selection::FactoryAccess;
  friend struct dist::selection::FactoryAccess;

  Callback _create;
};

template <typename Entries, typename Id>
constexpr const auto &lookup(const Entries &entries, const Id id) {
  for (const auto &entry : entries) {
    if (entry.id == id) {
      return entry;
    }
  }
  throw std::invalid_argument("Unknown component ID");
}

template <typename Entries, typename Id>
constexpr std::string_view name(const Entries &entries, const Id id) {
  for (const auto &entry : entries) {
    if (entry.id == id) {
      return entry.name;
    }
  }
  return "<invalid>";
}

template <typename Entries> auto names(const Entries &entries) {
  using Id = std::remove_cvref_t<decltype((*std::begin(entries)).id)>;
  std::unordered_map<std::string, Id> result;
  for (const auto &entry : entries) {
    result.emplace(entry.name, entry.id);
    if constexpr (requires { entry.aliases; }) {
      for (const std::string_view alias : entry.aliases) {
        if (!alias.empty()) {
          result.emplace(alias, entry.id);
        }
      }
    }
  }
  return result;
}

} // namespace kaminpar::component
