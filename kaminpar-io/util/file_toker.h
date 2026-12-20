/*******************************************************************************
 * Tokener that transforms a text file into tokens.
 *
 * @file:   file_toker.h
 * @author: Daniel Seemaier
 * @date:   26.10.2022
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kaminpar-io/util/io_exception.h"

namespace kaminpar::io {

class MappedFileToker {
public:
  explicit MappedFileToker(
      const std::string &filename,
      const std::size_t begin = 0,
      const std::size_t end = std::numeric_limits<std::size_t>::max()
  ) {
    _fd = open(filename.c_str(), O_RDONLY);
    if (_fd == -1) {
      throw IOException("Cannot open input file");
    }

    struct stat file_info{};
    if (fstat(_fd, &file_info) == -1) {
      close(_fd);
      throw IOException("Cannot get input file status");
    }

    if (file_info.st_size == 0) {
      close(_fd);
      throw IOException("Input file is empty");
    }

    _length = static_cast<std::size_t>(file_info.st_size);

    _contents = static_cast<char *>(mmap(nullptr, _length, PROT_READ, MAP_PRIVATE, _fd, 0));
    if (_contents == MAP_FAILED) {
      close(_fd);
      throw IOException("Cannot map input file into memory");
    }

    _owns_mapping = true;
    set_bounds(begin, end);
  }

  MappedFileToker(const MappedFileToker &parent, const std::size_t begin, const std::size_t end)
      : _fd(-1),
        _length(parent._length),
        _contents(parent._contents),
        _owns_mapping(false) {
    set_bounds(begin, end);
  }

  MappedFileToker(const MappedFileToker &) = delete;
  MappedFileToker &operator=(const MappedFileToker &) = delete;

  ~MappedFileToker() {
    if (_owns_mapping) {
      munmap(_contents, _length);
      close(_fd);
    }
  }

  void reset() {
    _position = _begin;
  }

  void seek(const std::size_t position) {
    if (position < _begin || position > _end) [[unlikely]] {
      throw IOException("Cannot seek outside of the input file bounds");
    }
    _position = position;
  }

  [[nodiscard]] std::size_t advance_to_line_begin(std::size_t position) const {
    if (position < _begin || position > _end) [[unlikely]] {
      throw IOException("Cannot seek outside of the input file bounds");
    }
    if (position <= _begin) {
      return _begin;
    }
    if (position >= _end) {
      return _end;
    }

    while (position < _end && _contents[position - 1] != '\n') {
      ++position;
    }

    return position;
  }

  inline void skip_spaces() {
    while (valid_position() && current() == ' ') {
      advance();
    }
  }

  inline void skip_line() {
    while (valid_position() && current() != '\n') {
      advance();
    }

    if (valid_position()) {
      advance();
    }
  }

  // Vertex IDs typically have several digits. Read a word at a time, keeping
  // a ninth byte in bounds so we can distinguish an eight-digit ID from a
  // longer token. Fall back to the checked parser at chunk ends.
  inline std::uint64_t scan_vertex_id() {
    if constexpr (std::endian::native == std::endian::little) {
      if (_position < _end && _end - _position >= 9) {
        std::uint64_t word;
        std::memcpy(&word, _contents + _position, sizeof(word));

        // The first non-digit sets its high bit in at least one of the
        // following operations. Earlier ASCII digits cannot carry or borrow.
        const auto stop = ((word + 0x4646464646464646ull) | (word - 0x3030303030303030ull)) &
                          0x8080808080808080ull;
        const int digits = std::countr_zero(stop) / 8;
        if (digits > 0 &&
            (digits < 8 || static_cast<unsigned>(_contents[_position + 8] - '0') > 9)) {
          _position += digits;
          skip_spaces();

          // Align the decimal digits at the high end, then combine pairs of
          // 1, 2 and 4 digits in parallel within the word.
          const auto values = (word & 0x0f0f0f0f0f0f0f0full) << (8 * (8 - digits));
          const auto pairs = (values * 10 + (values >> 8)) & 0x00ff00ff00ff00ffull;
          const auto quads = (pairs * 100 + (pairs >> 16)) & 0x0000ffff0000ffffull;
          return (quads & 0xffffu) * 10000 + (quads >> 32);
        }
      }
    }
    return scan_uint();
  }

  inline std::uint64_t scan_uint() {
    std::size_t position = _position;
    if (position >= _end) [[unlikely]] {
      throw IOException("Expected unsigned integer");
    }

    std::uint64_t digit = static_cast<unsigned char>(_contents[position]) - '0';
    if (digit > 9) [[unlikely]] {
      throw IOException("Expected unsigned integer");
    }

    std::uint64_t number = 0;
    do {
      number = number * 10 + digit;
      ++position;
      if (position == _end) {
        break;
      }
      digit = static_cast<unsigned char>(_contents[position]) - '0';
    } while (digit <= 9);

    // Every decimal integer with at most 19 digits fits in uint64_t. For longer
    // tokens, unsigned wraparound above is defined; reparse with overflow checks
    // before using the result, including tokens with arbitrarily many leading zeros.
    if (position - _position > 19) [[unlikely]] {
      constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
      number = 0;
      for (std::size_t checked_position = _position; checked_position < position;
           ++checked_position) {
        const std::uint64_t checked_digit =
            static_cast<unsigned char>(_contents[checked_position]) - '0';
        if (number >= kMax / 10) [[unlikely]] {
          if (number > kMax / 10 || checked_digit > kMax % 10) {
            _position = checked_position;
            throw IOException("Unsigned integer is too large");
          }
        }
        number = number * 10 + checked_digit;
      }
    }

    while (position < _end && _contents[position] == ' ') {
      ++position;
    }

    _position = position;
    return number;
  }

  inline void skip_uint() {
    if (!current_is_digit()) [[unlikely]] {
      throw IOException("Expected unsigned integer");
    }

    while (current_is_digit()) {
      advance();
    }

    skip_spaces();
  }

  inline void consume_string(const char *str) {
    std::size_t i = 0;
    while (str[i] != '\0') {
      if (!valid_position() || str[i] != current()) [[unlikely]] {
        throw IOException("Unexpected character in input file");
      }

      advance();
      ++i;
    }
  }

  inline void consume_char(const char ch) {
    if (!valid_position() || current() != ch) [[unlikely]] {
      throw IOException("Unexpected character in input file");
    }

    advance();
  }

  inline bool test_string(const char *str) {
    std::size_t pos = _position;
    bool match = true;
    std::size_t i = 0;

    while (str[i] != '\0') {
      if (!valid_position() || str[i] != current()) {
        match = false;
        break;
      }
      advance();
      ++i;
    }

    _position = pos;
    return match;
  }

  [[nodiscard]] inline bool valid_position() const {
    return _position < _end;
  }

  [[nodiscard]] inline char current() const {
    return _contents[_position];
  }

  [[nodiscard]] inline bool current_is_digit() const {
    return valid_position() && static_cast<unsigned char>(current() - '0') <= 9;
  }

  inline void advance() {
    ++_position;
  }

  [[nodiscard]] inline std::size_t position() const {
    return _position;
  }

  [[nodiscard]] inline std::size_t length() const {
    return _length;
  }

  [[nodiscard]] inline const char *contents() const {
    return _contents;
  }

  // Drop the resident pages of a completed input window. The mapping remains
  // readable. Include a shared boundary page only after its last row was read.
  void release_pages(const std::size_t begin, const std::size_t end) const {
    if (begin > end || end > _length) {
      throw IOException("Invalid input file window");
    }
    static const std::size_t page_size = ::getpagesize();
    const std::size_t first = begin - begin % page_size;
    const std::size_t last = end - end % page_size;
    if (first < last) {
      ::madvise(_contents + first, last - first, MADV_DONTNEED);
    }
  }

private:
  void set_bounds(const std::size_t begin, const std::size_t end) {
    const std::size_t bounded_end = std::min(end, _length);
    if (begin > bounded_end || bounded_end > _length) [[unlikely]] {
      throw IOException("Invalid input file bounds");
    }

    _begin = begin;
    _end = bounded_end;
    _position = _begin;
  }

  int _fd = -1;
  std::size_t _position = 0;
  std::size_t _length = 0;
  char *_contents = nullptr;
  std::size_t _begin = 0;
  std::size_t _end = 0;
  bool _owns_mapping = false;
};

} // namespace kaminpar::io
