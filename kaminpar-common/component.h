/**
 * @file kaminpar-common/component.h
 * @brief Looks up component descriptors and maps their names and aliases to IDs.
 */
#pragma once

#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace kaminpar::component {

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
