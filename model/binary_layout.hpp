#pragma once
#include <climits>
#include <cstdint>
#include <limits>

// The Python readers and writers use little-endian NumPy <f8 and <i4.
// Native binary I/O is only valid on hosts with the same representation.
static_assert(CHAR_BIT == 8 && sizeof(std::int32_t) == 4);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "The sampler requires little-endian records");
#ifdef __FLOAT_WORD_ORDER__
static_assert(__FLOAT_WORD_ORDER__ == __ORDER_LITTLE_ENDIAN__, "The sampler requires little-endian doubles");
#endif
#elif !defined(_WIN32)
#error "Cannot verify the sampler's little-endian binary layout with this compiler"
#endif
