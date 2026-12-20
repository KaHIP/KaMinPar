/*******************************************************************************
 * Batched decoding of 32-bit sorted neighbor differences.
 *
 * The adaptive width sets and gap prefix sums follow Ginger's AdaptiveGap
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

#include "kaminpar-common/graph_compression/varint.h"
#include "kaminpar-common/inline.h"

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
// Return the payload just past the complete groups, for streaming batches.
template <bool packed>
inline const Byte *unpack(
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
  // Keep the four-group unroll for ordinary StreamVByte. Adaptive groups
  // also need shifts and masks, and usually end after one or two groups.
  if constexpr (!packed) {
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
  }
  for (; n >= 4; n -= 4, out += 4, ++controls) {
    store(scan(data, *controls), out);
    data += table.bytes[*controls];
  }
  if (n) {
    auto tail = _mm_add_epi32(scan(data, *controls), _mm_shuffle_epi32(carry, 0xff));
#ifdef __AVX512VL__
    _mm_mask_storeu_epi32(out, (1u << n) - 1, tail);
#else
    std::memcpy(out, &tail, n * sizeof(ID));
#endif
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
    if (lanes == 4)
      data += table.bytes[c];
  }
#endif
  return data;
}

inline void stream(const Byte *input, ID initial, ID *out, std::size_t n) {
  unpack<false>(kTables[0], input, input + (n + 3) / 4, initial, out, n);
}

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
struct Code {
  Byte bits;
  Byte lane;
};
inline constexpr auto kCodes = [] {
  std::array<std::array<Code, 33>, 16> table{};
  for (unsigned b = 0; b < 16; ++b) {
    const auto &w = kBooks[b];
    for (unsigned len = 0; len <= 32; ++len) {
      const Byte lane = (len > w[0]) + (len > w[1]) + (len > w[2]);
      table[b][len] = {w[lane], lane};
    }
  }
  return table;
}();

// A lookup returns the costs for all books at once. Entry zero contributes
// nothing for missing lanes in the last group. A real zero still takes a lane.
struct alignas(16) WidthCosts {
  Byte bits[16];
  Byte wide[16];
};
inline constexpr auto kCosts = [] {
  std::array<WidthCosts, 33> table{};
  for (unsigned len = 1; len <= 32; ++len) {
    for (unsigned b = 0; b < 16; ++b) {
      table[len].bits[b] = kCodes[b][len].bits;
      table[len].wide[b] = kCodes[b][len].lane != 0;
    }
  }
  return table;
}();

struct Choice {
  unsigned book;
  std::size_t controls;
};

inline unsigned required_bits(ID x) {
  return std::bit_width(x | ID{1});
}

template <typename Score>
KAMINPAR_INLINE unsigned score_groups(std::span<const ID> gaps, Score &&add) {
  unsigned max_bits = 0;
  auto score = [&](unsigned a, unsigned b, unsigned c, unsigned d) {
    const unsigned bits = std::max(std::max(a, b), std::max(c, d));
    max_bits = std::max(max_bits, bits);
    add(a, b, c, d, bits);
  };
  std::size_t i = 0;
  for (; i + 4 <= gaps.size(); i += 4) {
    score(
        required_bits(gaps[i]),
        required_bits(gaps[i + 1]),
        required_bits(gaps[i + 2]),
        required_bits(gaps[i + 3])
    );
  }
  if (i < gaps.size()) {
    score(
        required_bits(gaps[i]),
        i + 1 < gaps.size() ? required_bits(gaps[i + 1]) : 0,
        i + 2 < gaps.size() ? required_bits(gaps[i + 2]) : 0,
        0
    );
  }
  return max_bits;
}

#if defined(__AVX2__)
// Process the 16 books in parallel, one lane per book. Short rows can also
// omit zero control bytes, so their score includes the size of the controls.
template <bool sparse> inline Choice choose_vector(std::span<const ID> gaps) {
  constexpr auto limits = [] {
    std::array<Byte, 16> result{};
    for (unsigned b = 0; b < 16; ++b)
      result[b] = kBooks[b].back();
    return result;
  }();
  const auto groups = (gaps.size() + 3) / 4;
  auto load = [](const Byte *p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  };

  __m128i small = _mm_setzero_si128(), wide = small;
  __m256i large = _mm256_setzero_si256();
  const auto max_bits = score_groups(gaps, [&](auto a, auto b, auto c, auto d, auto bits) {
    const auto ab = _mm_add_epi8(load(kCosts[a].bits), load(kCosts[b].bits));
    const auto cd = _mm_add_epi8(load(kCosts[c].bits), load(kCosts[d].bits));
    const auto round = _mm_add_epi8(_mm_add_epi8(ab, cd), _mm_set1_epi8(7));
    if constexpr (sparse) {
      const auto bytes = _mm_and_si128(_mm_srli_epi16(round, 3), _mm_set1_epi8(31));
      small = _mm_adds_epu8(small, bytes);
      wide = _mm_add_epi8(wide, load(kCosts[bits].wide));
    } else {
      const auto bytes = _mm256_srli_epi16(_mm256_cvtepu8_epi16(round), 3);
      large = _mm256_add_epi16(large, bytes);
    }
  });

  const auto invalid = _mm_cmpgt_epi8(_mm_set1_epi8(max_bits), load(limits.data()));
  if constexpr (sparse) {
    static_assert([] {
      for (unsigned b = 1; b < 16; ++b)
        if (kBooks[b].back() > 28)
          return false;
      return true;
    }());
    // At most 16 groups. All books except book 0 use at most 14 payload
    // bytes per group, plus one control. Only book 0 can saturate at 255.
    // In that case it either loses to a smaller valid book or is the only
    // valid one, and wins the tie with the invalid books.
    const auto count = _mm_min_epu8(_mm_add_epi8(wide, _mm_set1_epi8(2)), _mm_set1_epi8(groups));
    const auto sizes = _mm_or_si128(_mm_adds_epu8(small, count), invalid);
    const auto ids = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const auto low = _mm_unpacklo_epi8(ids, sizes), high = _mm_unpackhi_epi8(ids, sizes);
    const auto key = _mm_minpos_epu16(_mm_min_epu16(low, high));
    const auto best = static_cast<unsigned>(_mm_extract_epi8(key, 0));
    return {best, static_cast<unsigned>(_mm_extract_epi8(_mm_shuffle_epi8(count, key), 0))};
  } else {
    const auto sizes = _mm256_or_si256(large, _mm256_cvtepi8_epi16(invalid));
    const auto low = _mm_minpos_epu16(_mm256_castsi256_si128(sizes));
    const auto high = _mm_minpos_epu16(_mm256_extracti128_si256(sizes, 1));
    const unsigned best = _mm_extract_epi16(low, 0) <= _mm_extract_epi16(high, 0)
                              ? _mm_extract_epi16(low, 1)
                              : _mm_extract_epi16(high, 1) + 8;
    return {best, groups};
  }
}
#endif

// Sum rounded group sizes, preserving the original exhaustive search's
// ordering on ties. The fixed-size inner loop runs across books, not gaps.
template <typename Cost, bool try_sparse> inline Choice choose_scalar(std::span<const ID> gaps) {
  const std::size_t groups = (gaps.size() + 3) / 4;
  std::array<Cost, 16> sizes{};
  std::array<Byte, 16> wide{};
  const auto max_bits = score_groups(gaps, [&](auto a, auto b, auto c, auto d, auto bits) {
    for (unsigned k = 0; k < 16; ++k) {
      const Byte total =
          kCosts[a].bits[k] + kCosts[b].bits[k] + kCosts[c].bits[k] + kCosts[d].bits[k];
      sizes[k] += (total + 7) / 8;
      if constexpr (try_sparse)
        wide[k] += kCosts[bits].wide[k];
    }
  });

  auto count = [&](unsigned k) -> std::size_t {
    if constexpr (try_sparse)
      return std::min<std::size_t>(groups, 2u + wide[k]);
    return groups;
  };
  // Pay for the controls only when their size varies by book. The
  // maximum payload for a 16-bit score is 4095 groups of 16 bytes.
  if constexpr (sizeof(Cost) == 2) {
    std::uint32_t best = UINT32_MAX;
    for (unsigned k = 0; k < 16; ++k) {
      const auto bytes = sizes[k] + (try_sparse ? count(k) : 0);
      // The book number in the low bits gives deterministic ties.
      const auto key = (static_cast<std::uint32_t>(bytes) << 4) | k;
      best = std::min(best, kBooks[k][3] >= max_bits ? key : UINT32_MAX);
    }
    return {best & 15, count(best & 15)};
  }
  unsigned best = 0;
  auto best_size = sizes[0] + count(0);
  for (unsigned b = 1; b < 16; ++b) {
    const auto size = sizes[b] + count(b);
    if (kBooks[b][3] >= max_bits && size < best_size) {
      best_size = size;
      best = b;
    }
  }
  return {best, count(best)};
}

inline Choice choose(std::span<const ID> gaps) {
#if defined(__AVX2__)
  if (gaps.size() <= 64)
    return choose_vector<true>(gaps);
  if (gaps.size() <= 4 * (UINT16_MAX / 16))
    return choose_vector<false>(gaps);
#else
  if (gaps.size() <= 64)
    return choose_scalar<std::uint16_t, true>(gaps);
  // One group uses at most 16 payload bytes, including byte rounding.
  if (gaps.size() <= 4 * (UINT16_MAX / 16))
    return choose_scalar<std::uint16_t, false>(gaps);
#endif
  return choose_scalar<std::size_t, false>(gaps);
}

// The low four bits select the width set. Bit 4 replaces the control
// stream with a 16-bit presence mask and only the nonzero control bytes.
// With padded=true, the caller must reserve 15 extra writable bytes.
template <bool padded = false> inline Byte *encode(std::span<const ID> gaps, Byte *output) {
  const auto [book, control_bytes] = choose(gaps);
  const bool sparse = control_bytes < (gaps.size() + 3) / 4;
  *output++ = book | (sparse ? 16 : 0);
  Byte *controls = output + (sparse ? 2 : 0);
  Byte *payload = output + control_bytes;
  std::uint16_t mask = 0;
  const auto &codes = kCodes[book];

  // Every full group fits in 128 bits. The graph builder reserves 15
  // bytes of padding after each worker's scratch space, so the next
  // group can overwrite the unused high bytes of the previous store.
  auto pack = [&]<bool full>(std::size_t i) {
    const auto left = gaps.size() - i;
    const ID a = gaps[i], b = full || left > 1 ? gaps[i + 1] : 0;
    const ID c = full || left > 2 ? gaps[i + 2] : 0, d = full ? gaps[i + 3] : 0;
    const auto ca = codes[std::bit_width(a)], cb = codes[std::bit_width(b)];
    const auto cc = codes[std::bit_width(c)], cd = codes[std::bit_width(d)];
    const Byte control = ca.lane | (cb.lane << 2) | (cc.lane << 4) | (cd.lane << 6);
    if (!sparse || control) {
      *controls++ = control;
      if (sparse)
        mask |= 1u << (i / 4);
    }
    const std::uint64_t ab = a | (std::uint64_t{b} << ca.bits);
    const std::uint64_t cd_pair = c | (std::uint64_t{d} << cc.bits);
    const __uint128_t word = ab | (__uint128_t{cd_pair} << (ca.bits + cb.bits));
    const auto bits = ca.bits + (full || left > 1 ? cb.bits : 0) +
                      (full || left > 2 ? cc.bits : 0) + (full ? cd.bits : 0);
    const auto bytes = (bits + 7) / 8;
    std::memcpy(payload, &word, padded ? sizeof(word) : bytes);
    payload += bytes;
  };
  std::size_t i = 0;
  for (; i + 4 <= gaps.size(); i += 4)
    pack.template operator()<true>(i);
  if (i < gaps.size())
    pack.template operator()<false>(i);
  if (sparse)
    std::memcpy(output, &mask, sizeof(mask));
  return payload;
}

// An unsigned ID or a zigzagged difference of two 32-bit IDs needs at most
// five bytes. The same padding used for SIMD payload loads covers this load.
KAMINPAR_INLINE std::uint64_t read_varint(const Byte **data) {
#if defined(__BMI2__) && defined(__AVX2__) && defined(__x86_64__)
  std::uint64_t word;
  std::memcpy(&word, *data, sizeof(word));
  // Isolate all bits through the first clear continuation bit, then
  // strip continuation bits. The zigzag value can use 33 payload bits.
  const auto ends = ~word & 0x8080808080ull;
  *data += 1 + (std::countr_zero(ends) >> 3);
  return _pext_u64(word, (ends ^ (ends - 1)) & 0x7f7f7f7f7full);
#else
  return varint_decode_loop<std::uint64_t>(data);
#endif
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
#if defined(__AVX512VBMI2__) && defined(__AVX512VL__)
      // A set bit consumes one control byte. All absent groups use code zero.
      const auto bytes = _mm_maskz_expandloadu_epi8(mask, data);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(expanded), bytes);
      data += std::popcount(mask);
#else
      std::memset(expanded, 0, sizeof(expanded));
      while (mask) {
        expanded[std::countr_zero(mask)] = *data++;
        mask &= mask - 1;
      }
#endif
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
    unpack<true>(kTables[book], control, payload, initial, out, count);
  }

  // The caller supplies space for count rounded up to four IDs. Only the
  // last batch can end in a partial group. Keep the payload pointer from
  // unpack so that subsequent batches need no second length lookup.
  void read_batch(ID initial, ID *out, std::size_t count) {
    const std::size_t groups = (count + 3) / 4;
#ifdef __AVX2__
    count = groups * 4;
#endif
    payload = unpack<true>(kTables[book], control, payload, initial, out, count);
    control += groups;
  }
};
#endif

} // namespace kaminpar::batch_gaps
