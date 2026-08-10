// packed_storage.hpp -- the registry that makes a narrow storage format usable.
//
// A packed format is a float layout that is not one of the compiler's own
// arithmetic types: it has no operators and does not convert to double, so
// that nothing outside the accessor layer can compute in it by accident. f20
// and f16 are the two that exist today.
//
// Each format specializes the trait below in its own header and supplies
//
//   value          true
//   eps            the step above 1.0, as a double
//   load(p, i)     element i of an array of ST, widened to double
//   store(p, i, v) round v to the format and write it to element i
//
// The accessors branch on `value` alone and never name a format, so adding a
// third one means writing one header and including it -- neither this file nor
// Accessor.hpp has to change.

#ifndef PACKED_STORAGE_HPP
#define PACKED_STORAGE_HPP

#include <cstddef>
#include <limits>
#include <type_traits>

// Expands to nothing outside nvcc, so the same headers serve the CPU tree and
// the host passes of the CUDA tree.
#if !defined(GMRES_HD)
#  if defined(__CUDACC__)
#    define GMRES_HD __host__ __device__
#  else
#    define GMRES_HD
#  endif
#endif

template <typename ST>
struct packed_storage : std::false_type {};

// Machine epsilon of a storage type, as a double: from the trait for a packed
// format, from numeric_limits for a native one. Asking numeric_limits directly
// would not do -- it is not specialized for the packed formats, and its
// primary template hands back a value-initialized ST, which for f20 does not
// even convert to double.
template <typename ST>
constexpr double storage_eps_of()
{
    if constexpr (packed_storage<ST>::value)
        return packed_storage<ST>::eps;
    else
        return static_cast<double>(std::numeric_limits<ST>::epsilon());
}

template <typename ST>
inline constexpr double storage_eps_v = storage_eps_of<ST>();

#endif // PACKED_STORAGE_HPP
