/*******************************************************************************
 * SIMD sorting and gap formation for unweighted AdaptiveGap neighborhoods.
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#ifdef __AVX512F__
#include <immintrin.h>

#include "kaminpar-common/inline.h"

namespace kaminpar::batch_gaps {

// Sort up to 256 unsigned IDs in registers using a bitonic network.
// In a compare-exchange layer, lane i is paired with lane i XOR stride.
// The mask selects which lanes receive the upper member of the pair.
template <int stride, unsigned mask> KAMINPAR_INLINE __m512i exchange(__m512i x) {
  const __m512i y = [&] {
    if constexpr (stride == 1)
      return _mm512_shuffle_epi32(x, _MM_PERM_CDAB);
    if constexpr (stride == 2)
      return _mm512_shuffle_epi32(x, _MM_PERM_BADC);
    if constexpr (stride == 4)
      return _mm512_shuffle_i32x4(x, x, 0xb1);
    return _mm512_shuffle_i32x4(x, x, 0x4e);
  }();
  return _mm512_mask_max_epu32(_mm512_min_epu32(x, y), mask, x, y);
}

template <unsigned size, bool down> KAMINPAR_INLINE void merge_runs(__m512i *data) {
  if constexpr (size == 1) {
    constexpr unsigned flip = down ? 0xffff : 0;
    auto x = exchange<8, 0xff00 ^ flip>(data[0]);
    x = exchange<4, 0xf0f0 ^ flip>(x);
    x = exchange<2, 0xcccc ^ flip>(x);
    data[0] = exchange<1, 0xaaaa ^ flip>(x);
  } else {
    constexpr auto half = size / 2;
    for (unsigned i = 0; i < half; ++i) {
      auto x = data[i], y = data[i + half];
      data[i] = down ? _mm512_max_epu32(x, y) : _mm512_min_epu32(x, y);
      data[i + half] = down ? _mm512_min_epu32(x, y) : _mm512_max_epu32(x, y);
    }
    merge_runs<half, down>(data);
    merge_runs<half, down>(data + half);
  }
}

template <unsigned size, bool down> KAMINPAR_INLINE void bitonic_sort(__m512i *data) {
  if constexpr (size == 1) {
    auto x = exchange<1, 0x6666>(data[0]);
    x = exchange<2, 0x3c3c>(x);
    x = exchange<1, 0x5a5a>(x);
    x = exchange<4, 0x0ff0>(x);
    x = exchange<2, 0x33cc>(x);
    data[0] = exchange<1, 0x55aa>(x);
  } else {
    bitonic_sort<size / 2, false>(data);
    bitonic_sort<size / 2, true>(data + size / 2);
  }
  merge_runs<size, down>(data);
}

template <unsigned size> inline void sort_group(std::span<std::uint32_t> row) {
  static_assert(std::has_single_bit(size) && size <= 16);
  // Pad incomplete lanes with UINT32_MAX. Do not access adjacent rows.
  __m512i data[size];
  const auto full = row.size() / 16;
  const __mmask16 mask = (1u << (row.size() % 16)) - 1;
  for (unsigned i = 0; i < size; ++i) {
    if (i < full)
      data[i] = _mm512_loadu_si512(row.data() + 16 * i);
    else if (i == full)
      data[i] = _mm512_mask_loadu_epi32(_mm512_set1_epi32(-1), mask, row.data() + 16 * i);
    else
      data[i] = _mm512_set1_epi32(-1);
  }
  bitonic_sort<size, false>(data);
  for (unsigned i = 0; i < full; ++i)
    _mm512_storeu_si512(row.data() + 16 * i, data[i]);
  if (full < size)
    _mm512_mask_storeu_epi32(row.data() + 16 * full, mask, data[full]);
}

inline void sort_small(std::span<std::uint32_t> row) {
  if (row.size() <= 16)
    sort_group<1>(row);
  else if (row.size() <= 32)
    sort_group<2>(row);
  else if (row.size() <= 64)
    sort_group<4>(row);
  else if (row.size() <= 128)
    sort_group<8>(row);
  else
    sort_group<16>(row);
}

// Check order, find runs of at least three IDs and form the remaining
// differences in registers. Return true for a gap list, otherwise leave
// the sorted row for interval encoding.
inline bool make_short_gaps(std::span<std::uint32_t> row) {
  const __mmask16 mask = (1u << row.size()) - 1;
  auto ids = _mm512_mask_loadu_epi32(_mm512_set1_epi32(-1), mask, row.data());
  const auto zero = _mm512_setzero_si512();
  auto previous = _mm512_alignr_epi32(ids, zero, 15);
  if (_mm512_cmplt_epu32_mask(ids, previous)) {
    bitonic_sort<1, false>(&ids);
    previous = _mm512_alignr_epi32(ids, zero, 15);
  }
  const auto gaps = _mm512_sub_epi32(ids, previous);
  const unsigned ones = _mm512_cmpeq_epi32_mask(gaps, _mm512_set1_epi32(1)) & mask & 0xfffe;
  const bool interval = (ones & (ones >> 1)) != 0;
  _mm512_mask_storeu_epi32(row.data(), mask, interval ? ids : gaps);
  return !interval;
}

// Bit i marks a run of at least three IDs beginning at i (at most 64 IDs).
inline std::uint64_t interval_triples(std::span<const std::uint32_t> row) {
  std::uint64_t adjacent = 0;
  const auto one = _mm512_set1_epi32(1);
  for (std::size_t i = 1; i < row.size(); i += 16) {
    const auto lanes = std::min<std::size_t>(16, row.size() - i);
    const __mmask16 mask = (1u << lanes) - 1;
    const auto values = _mm512_maskz_loadu_epi32(mask, row.data() + i);
    const auto previous = _mm512_maskz_loadu_epi32(mask, row.data() + (i - 1));
    const auto ones = _mm512_cmpeq_epi32_mask(_mm512_sub_epi32(values, previous), one);
    adjacent |= static_cast<std::uint64_t>(ones) << (i - 1);
  }
  return adjacent & (adjacent >> 1);
}

// Strip all three lanes of each triple, including overlapping triples in longer runs.
inline unsigned compact_residuals(std::span<std::uint32_t> row, const std::uint64_t triples) {
  auto n = row.size();
  if (triples) {
    auto keep = ~(triples | (triples << 1) | (triples << 2)) & (UINT64_MAX >> (64 - n));
    n = 0;
    for (unsigned i = 0; keep; i += 16, keep >>= 16) {
      const auto lanes = static_cast<__mmask16>(keep);
      const auto values = _mm512_maskz_loadu_epi32(lanes, row.data() + i);
      _mm512_mask_compressstoreu_epi32(row.data() + n, lanes, values);
      n += std::popcount(static_cast<unsigned>(lanes));
    }
  }
  // Delta encode backward so that every predecessor is read before it is overwritten.
  for (std::size_t i = n; i > 1; --i)
    row[i - 1] -= row[i - 2];
  return static_cast<unsigned>(n);
}

} // namespace kaminpar::batch_gaps
#endif
