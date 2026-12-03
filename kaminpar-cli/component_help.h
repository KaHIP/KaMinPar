/**
 * @file kaminpar-cli/component_help.h
 * @brief Formats component names, aliases and descriptions for command-line help.
 */
#pragma once

#include <string>

namespace kaminpar::cli {

template <typename Entries> std::string choice_help(std::string heading, const Entries &entries) {
  for (const auto &entry : entries) {
    heading += "\n  - ";
    heading += entry.name;
    if constexpr (requires { entry.aliases; }) {
      for (const auto alias : entry.aliases) {
        if (!alias.empty()) {
          heading += " / ";
          heading += alias;
        }
      }
    }
    heading += ": ";
    heading += entry.description;
  }
  return heading;
}

} // namespace kaminpar::cli
