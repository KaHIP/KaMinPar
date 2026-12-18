/*******************************************************************************
 * Prefix varints for 32-bit graph payloads. The fifth byte case has room
 * for an extra bit for a marked degree or a zigzag first-neighbor gap.
 ******************************************************************************/
#pragma once

#include <cstdint>
#include <cstring>

namespace kaminpar::prefix_varint {

inline void encode(const std::uint64_t x, std::uint8_t **ptr) {
  auto *p = *ptr;
  if (x < (1u << 7)) {
    *p = x;
    *ptr = p + 1;
  } else if (x < (1u << 14)) {
    *p = 0x80 | (x & 63);
    p[1] = x >> 6;
    *ptr = p + 2;
  } else if (x < (1u << 21)) {
    *p = 0xc0 | (x & 31);
    p[1] = x >> 5;
    p[2] = x >> 13;
    *ptr = p + 3;
  } else if (x < (1u << 28)) {
    *p = 0xe0 | (x & 15);
    p[1] = x >> 4;
    p[2] = x >> 12;
    p[3] = x >> 20;
    *ptr = p + 4;
  } else {
    *p = 0xf0 | (x >> 32);
    const auto low = static_cast<std::uint32_t>(x);
    std::memcpy(p + 1, &low, 4);
    *ptr = p + 5;
  }
}

inline std::uint64_t decode(const std::uint8_t **ptr) {
  auto *p = *ptr;
  const unsigned c = *p;
  if (c < 128) {
    *ptr = p + 1;
    return c;
  }
  if (c < 192) {
    *ptr = p + 2;
    return (c & 63) | (p[1] << 6);
  }
  if (c < 224) {
    *ptr = p + 3;
    return (c & 31) | (p[1] << 5) | (p[2] << 13);
  }
  if (c < 240) {
    *ptr = p + 4;
    return (c & 15) | (p[1] << 4) | (p[2] << 12) | (p[3] << 20);
  }
  std::uint32_t low;
  std::memcpy(&low, p + 1, 4);
  *ptr = p + 5;
  return (std::uint64_t(c & 1) << 32) | low;
}

} // namespace kaminpar::prefix_varint
