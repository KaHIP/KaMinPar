/*******************************************************************************
 * Batched decoding of 32-bit sorted neighbor differences.
 *
 * The adaptive width sets and four-group scan follow Ginger's AdaptiveGap
 * design (https://github.com/google/ginger/tree/main/ginger/graph/compression).
 * KaMinPar keeps the source-relative first neighbor and interval sections.
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace kaminpar::batch_gaps {

using ID = std::uint32_t;
using Byte = std::uint8_t;
using Book = std::array<Byte, 4>;
constexpr Book kBooks[] = {
    {8, 16, 24, 32},
    {12, 16, 20, 28},
    {8, 12, 20, 28},
    {4, 12, 20, 28},
    {8, 16, 20, 28},
    {8, 12, 16, 28},
    {16, 20, 24, 28},
    {10, 14, 18, 26},
    {6, 14, 22, 26},
    {6, 10, 18, 26},
    {14, 18, 22, 26},
    {6, 14, 18, 26},
    {2, 4, 8, 24},
    {8, 12, 16, 24},
    {12, 16, 20, 24},
    {6, 10, 14, 22}
};

struct alignas(16) Plan {
  Byte shuffle[16];
  ID shift[4];
  ID mask[4];
};
struct Table {
  Byte bytes[256];
  Plan plan[256];
};

inline Table make_table(const Book book) {
  Table table{};
  for (int c = 0; c < 256; ++c) {
    auto &plan = table.plan[c];
    unsigned offset = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned width = book[(c >> (2 * j)) & 3];
      plan.mask[j] = UINT32_MAX >> (32 - width);
      plan.shift[j] = offset % 8;
      for (unsigned k = 0; k < 4; ++k) {
        plan.shuffle[4 * j + k] = 8 * k < width + offset % 8 ? offset / 8 + k : 0x80;
      }
      offset += width;
    }
    table.bytes[c] = (offset + 7) / 8;
  }
  return table;
}

inline const auto kTables = [] {
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  std::array<Table, 16> tables;
#else
  std::array<Table, 1> tables;
#endif
  for (std::size_t i = 0; i < tables.size(); ++i)
    tables[i] = make_table(kBooks[i]);
  return tables;
}();

// The caller supplies 15 readable bytes at the end of the compressed array.
template <bool packed>
inline void unpack(
    const Table &table, const Byte *controls, const Byte *data, ID initial, ID *out, std::size_t n
) {
#ifdef __AVX2__
  auto scan = [&](const Byte *p, const Byte code) {
    const auto &s = table.plan[code];
    __m128i x = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)),
        _mm_load_si128(reinterpret_cast<const __m128i *>(s.shuffle))
    );
    if constexpr (packed) {
      x = _mm_and_si128(
          _mm_srlv_epi32(x, _mm_load_si128(reinterpret_cast<const __m128i *>(s.shift))),
          _mm_load_si128(reinterpret_cast<const __m128i *>(s.mask))
      );
    }
    x = _mm_add_epi32(x, _mm_slli_si128(x, 4));
    return _mm_add_epi32(x, _mm_slli_si128(x, 8));
  };
  __m128i carry = _mm_set1_epi32(initial);
  auto store = [&](const __m128i x, ID *dst) {
    carry = _mm_add_epi32(x, _mm_shuffle_epi32(carry, 0xff));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), carry);
  };
  for (; n >= 16; n -= 16, out += 16, controls += 4) {
    const auto a = controls[0], b = controls[1], c = controls[2], d = controls[3];
    const unsigned i = table.bytes[a], j = i + table.bytes[b], k = j + table.bytes[c];
    const auto w = scan(data, a), x = scan(data + i, b), y = scan(data + j, c),
               z = scan(data + k, d);
    data += k + table.bytes[d];
    store(w, out);
    store(x, out + 4);
    store(y, out + 8);
    store(z, out + 12);
  }
  for (; n >= 4; n -= 4, out += 4, ++controls) {
    store(scan(data, *controls), out);
    data += table.bytes[*controls];
  }
  if (n) {
    auto tail = _mm_add_epi32(scan(data, *controls), _mm_shuffle_epi32(carry, 0xff));
    std::memcpy(out, &tail, n * sizeof(ID));
  }
#else
  while (n) {
    const Byte c = *controls++;
    const auto &s = table.plan[c];
    const auto lanes = std::min<std::size_t>(n, 4);
    for (std::size_t j = 0; j < lanes; ++j) {
      ID word;
      std::memcpy(&word, data + s.shuffle[4 * j], sizeof(ID));
      initial += (word >> s.shift[j]) & s.mask[j];
      *out++ = initial;
    }
    n -= lanes;
    if (n)
      data += table.bytes[c];
  }
#endif
}

inline void stream(const Byte *input, ID initial, ID *out, std::size_t n) {
  unpack<false>(kTables[0], input, input + (n + 3) / 4, initial, out, n);
}

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
// The low four bits select the width set. Bit 4 replaces the control
// stream with a 16-bit presence mask and only the nonzero control bytes.
inline Byte *encode(std::span<const ID> gaps, Byte *output) {
  const std::size_t groups = (gaps.size() + 3) / 4;
  std::size_t best_size = SIZE_MAX;
  unsigned best = 0;
  bool sparse = false;
  unsigned max_bits = 0;
  for (auto v : gaps)
    max_bits = std::max<unsigned>(max_bits, std::bit_width(v));
  for (unsigned b = 0; b < 16; ++b) {
    const Book &width = kBooks[b];
    if (width[3] < max_bits)
      continue;
    std::size_t bytes = 0, nonzero = 0;
    unsigned bits = 0;
    bool wide = false;
    for (std::size_t i = 0; i < gaps.size(); ++i) {
      unsigned len = std::bit_width(gaps[i]);
      unsigned code = (len > width[0]) + (len > width[1]) + (len > width[2]);
      bits += width[code];
      wide |= code != 0;
      if ((i & 3) == 3 || i + 1 == gaps.size()) {
        bytes += (bits + 7) / 8;
        nonzero += wide;
        bits = 0;
        wide = false;
      }
    }
    const bool pack = groups <= 16 && nonzero + 2 < groups;
    bytes += pack ? nonzero + 2 : groups;
    if (bytes < best_size) {
      best_size = bytes;
      best = b;
      sparse = pack;
    }
  }

  *output++ = best | (sparse ? 16 : 0);
  Byte *controls = output + (sparse ? 2 : 0);
  Byte *payload = controls + groups;
  std::uint16_t mask = 0;
  const auto &width = kBooks[best];
  for (std::size_t i = 0; i < gaps.size(); i += 4) {
    Byte code = 0;
    unsigned used = 0;
    std::uint64_t word = 0;
    for (unsigned j = 0; j < 4 && i + j < gaps.size(); ++j) {
      const ID value = gaps[i + j];
      unsigned len = std::bit_width(value);
      unsigned lane = (len > width[0]) + (len > width[1]) + (len > width[2]);
      code |= lane << (2 * j);
      word |= std::uint64_t(value) << used;
      used += width[lane];
      while (used >= 8) {
        *payload++ = static_cast<Byte>(word);
        word >>= 8;
        used -= 8;
      }
    }
    if (used)
      *payload++ = static_cast<Byte>(word);
    if (!sparse || code) {
      *controls++ = code;
      if (sparse)
        mask |= 1u << (i / 4);
    }
  }
  if (sparse) {
    std::memcpy(output, &mask, 2);
    const auto length = payload - (output + 2 + groups);
    std::memmove(controls, output + 2 + groups, length);
    return controls + length;
  }
  return payload;
}

struct Reader {
  Byte expanded[16];
  const Byte *control;
  const Byte *payload;
  unsigned book;

  Reader(const Byte *data, std::size_t n) {
    const Byte tag = *data++;
    book = tag & 15;
    const auto groups = (n + 3) / 4;
    if (tag & 16) {
      std::uint16_t mask;
      std::memcpy(&mask, data, 2);
      data += 2;
      for (std::size_t i = 0; i < std::min<std::size_t>(16, groups); ++i) {
        expanded[i] = (mask & (1u << i)) ? *data++ : 0;
      }
      control = expanded;
      payload = data;
    } else {
      control = data;
      payload = data + groups;
    }
  }

  Reader(const Reader &) = delete;
  Reader &operator=(const Reader &) = delete;

  void read(ID initial, ID *out, std::size_t count) const {
    if (book == 0)
      unpack<false>(kTables[0], control, payload, initial, out, count);
    else
      unpack<true>(kTables[book], control, payload, initial, out, count);
  }

  void advance16() {
    for (int i = 0; i < 4; ++i)
      payload += kTables[book].bytes[*control++];
  }
};
#endif

} // namespace kaminpar::batch_gaps
