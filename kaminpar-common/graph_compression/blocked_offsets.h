/*******************************************************************************
 * Optional cache-line storage for immutable compressed row offsets.
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include <tbb/parallel_for.h>

#include "kaminpar-common/datastructures/compact_static_array.h"

namespace kaminpar {

// A block contains both endpoints of all 28 ranges, including the last one.
template <typename EdgeID> class BlockedOffsets {
  static constexpr std::size_t kRows = 28;
  struct alignas(64) Block {
    std::uint64_t base;
    std::uint16_t end[kRows];
  };
  static_assert(sizeof(Block) == 64);
  using Array = CompactStaticArray<EdgeID>;

public:
  explicit BlockedOffsets(Array offsets) : _flat(std::move(offsets)) {
    const auto n = _flat.size() - 1;
    const auto count = (n + kRows - 1) / kRows;
    if (n == 0 || count * sizeof(Block) >= _flat.memory_space())
      return;
    std::atomic<bool> fits{true};
    auto blocks = std::make_unique_for_overwrite<Block[]>(count);
    tbb::parallel_for(std::size_t{0}, count, [&](std::size_t b) {
      const auto i = b * kRows;
      const auto last = std::min(n, i + kRows);
      const auto base = _flat[i];
      if (_flat[last] - base > UINT16_MAX) {
        fits.store(false, std::memory_order_relaxed);
        return;
      }
      blocks[b].base = base;
      for (auto j = i; j < last; ++j)
        blocks[b].end[j - i] = _flat[j + 1] - base;
    });
    if (fits.load(std::memory_order_relaxed)) {
      _blocks = std::move(blocks);
      _size = n + 1;
      _width = _flat.byte_width();
      _flat = Array{};
      _restore = std::make_unique<std::once_flag>();
    }
  }

  std::pair<EdgeID, EdgeID> range(std::size_t u) const {
    if (!_blocks)
      return {_flat[u], _flat[u + 1]};
    const auto &block = _blocks[u / kRows];
    const auto j = u % kRows;
    return {block.base + (j == 0 ? 0 : block.end[j - 1]), block.base + block.end[j]};
  }

  std::size_t size() const {
    return _blocks ? _size : _flat.size();
  }
  std::size_t memory_space() const {
    return _flat.memory_space() + (_blocks ? ((_size - 1 + kRows - 1) / kRows) * sizeof(Block) : 0);
  }

  // Raw access is rare (e.g. serialization). Retain the public flat format.
  const Array &flat() const {
    if (_blocks)
      std::call_once(*_restore, [&] {
        _flat.resize(_width, _size);
        _flat.write(0, _blocks[0].base);
        for (std::size_t u = 0; u + 1 < _size; ++u)
          _flat.write(u + 1, range(u).second);
      });
    return _flat;
  }
  Array &flat() {
    std::as_const(*this).flat();
    _blocks.reset();
    return _flat;
  }
  void restrict(std::size_t size) {
    flat().restrict(size);
  }
  void unrestrict() {
    flat().unrestrict();
  }

private:
  mutable Array _flat;
  std::unique_ptr<Block[]> _blocks;
  std::unique_ptr<std::once_flag> _restore;
  std::size_t _size = 0;
  std::size_t _width = 0;
};

} // namespace kaminpar
