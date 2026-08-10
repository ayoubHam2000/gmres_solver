// f20.hpp -- 20-bit float: 1 sign / 7 exponent (bias 63) / 12 mantissa
//
// Storage: `f20` occupies 3 bytes (20 payload bits + 4 unused, held at 0).
// Layout is explicit little-endian within the element, so a buffer of f20
// is byte-for-byte identical on any host -- and, since the same code decodes
// it on the device, identical across the PCIe copy as well.
//
// Range: max finite ~3.7e19, min normal ~2.2e-19, min subnormal ~5.3e-23.
// Inf, NaN, signed zero and subnormals all behave per IEEE-754.
//
// This header is shared verbatim between the CPU and GPU trees. Everything in
// it is GMRES_HD, which expands to nothing when the translation unit is not
// being compiled by nvcc.
//
// Compared with f16, f20 trades a power-of-two size for exponent range: 7 bits
// against 5, so it holds any value a double can without underflow or overflow
// concerns, at the cost of an unaligned 3-byte access and a software decode.
// See f16.hpp for the other side of that trade.

#ifndef F20_HPP
#define F20_HPP

#include "packed_storage.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>

// ------------------------------------------------------------------- bitcast
// std::memcpy is a host function, so the device pass uses the CUDA intrinsics
// instead. Both are the same reinterpretation of the 64 bits.

GMRES_HD inline double f20_bits_as_double(std::uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    std::memcpy(&d, &u, 8);
    return d;
#endif
}

GMRES_HD inline std::uint64_t f20_double_as_bits(double d) {
#if defined(__CUDA_ARCH__)
    return static_cast<std::uint64_t>(__double_as_longlong(d));
#else
    std::uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
#endif
}

// ---------------------------------------------------------------- conversion
// These operate on the 20-bit payload held in the low bits of a uint32_t.

GMRES_HD inline double f20_bits_to_double(std::uint32_t x) {
    const std::uint32_t s = (x >> 19) & 1u;
    const std::uint32_t e = (x >> 12) & 0x7Fu;
    const std::uint32_t m =  x        & 0xFFFu;

    if (e == 0) {                                   // zero or subnormal
        const double v = double(m) * 0x1p-74;       // 2^(1 - 63 - 12)
        return s ? -v : v;
    }

    std::uint64_t u;
    if (e == 0x7F)                                  // inf / nan
        u = (std::uint64_t(s) << 63) | (0x7FFull << 52) | (std::uint64_t(m) << 40);
    else
        u = (std::uint64_t(s) << 63)
          | (std::uint64_t(e - 63 + 1023) << 52)
          | (std::uint64_t(m) << 40);

    return f20_bits_as_double(u);
}

// Rounds once, directly from double, round-to-nearest-even.
// Going via float would double-round: correct single rounding through an
// intermediate needs 2p+2 = 26 bits and float only has 24.
GMRES_HD inline std::uint32_t f20_bits_from_double(double d) {
    const std::uint64_t u = f20_double_as_bits(d);

    const std::uint32_t s = std::uint32_t(u >> 63);
    const std::int32_t  e = std::int32_t((u >> 52) & 0x7FF);
    const std::uint64_t m = u & 0xFFFFFFFFFFFFFull;

    if (e == 0x7FF)                                 // inf / nan
        return (s << 19) | (0x7Fu << 12) | (m ? 0x800u : 0u);
    if (e == 0)                                     // double subnormal: ~1e-308
        return s << 19;                             //   -> signed zero

    std::int32_t E = e - 1023 + 63;                 // rebias
    if (E >= 0x7F) return (s << 19) | (0x7Fu << 12);// overflow -> inf

    const std::uint64_t man = m | (1ull << 52);     // 53 bits, implicit at 52

    int shift = 40;                                 // 53 bits -> 13 bits
    if (E <= 0) { shift += 1 - E; E = 0; }          // denormalise
    if (shift > 63) return s << 19;                 // underflow -> signed zero

    const std::uint64_t lo   = man & ((1ull << shift) - 1);
    const std::uint64_t halfway = 1ull << (shift - 1);
    std::uint32_t       res  = std::uint32_t(man >> shift);
    if (lo > halfway || (lo == halfway && (res & 1u))) ++res;

    // res carries the implicit bit at position 12, worth one exponent step,
    // hence E-1. This also makes mantissa overflow bump the exponent for free,
    // including subnormal -> normal promotion and finite -> inf.
    const std::uint32_t base = (E > 0) ? (std::uint32_t(E - 1) << 12) : 0u;
    return (s << 19) | (base + res);
}

// -------------------------------------------------------------- storage type
struct f20 {
    std::uint8_t b[3];
};

static_assert(sizeof(f20) == 3, "f20 must be exactly 3 bytes");
static_assert(alignof(f20) == 1, "f20 must not introduce padding in arrays");

#define F20_SIZE 3

// Element i starts at byte 3i, so only every third element is 4-byte aligned.
// Both of these therefore go byte at a time. Widening the load to a single
// 32-bit read would be faster but reads one byte past the last element, which
// on the device can fault at the end of a cudaMalloc block; if that trade is
// ever worth making, over-allocate the buffer by one element first.
//
// Byte granularity is also what makes concurrent stores safe: neighbouring
// elements share a 32-bit word but never share a byte, and CUDA global stores
// are genuinely byte-addressable (st.global.u8, no read-modify-write), so two
// threads writing basis[i] and basis[i+1] cannot lose each other's update.
GMRES_HD inline void setf20(char* buf, std::size_t i, double val) {
    const std::uint32_t x = f20_bits_from_double(val);
    const std::size_t   k = i * F20_SIZE;
    buf[k]     = char( x        & 0xFF);
    buf[k + 1] = char((x >>  8) & 0xFF);
    buf[k + 2] = char((x >> 16) & 0x0F);            // top 4 bits kept zero
}

// The unsigned char casts are load-bearing: char is signed on most targets,
// so a byte of 0xF0 would otherwise sign-extend to 0xFFFFFFF0 when widened.
GMRES_HD inline double getf20(const char* buf, std::size_t i) {
    const std::size_t k = i * F20_SIZE;
    const std::uint32_t x =
          std::uint32_t(static_cast<unsigned char>(buf[k]))
        | (std::uint32_t(static_cast<unsigned char>(buf[k + 1])) << 8)
        | (std::uint32_t(static_cast<unsigned char>(buf[k + 2]) & 0x0Fu) << 16);
    return f20_bits_to_double(x);
}

// ------------------------------------------------------------------ registry
template <>
struct packed_storage<f20> : std::true_type {
    // 12 stored mantissa bits, so the step above 1.0 is 2^-12 ~ 2.44e-4.
    static constexpr double eps = 0x1p-12;

    GMRES_HD static double load(const f20 *p, std::size_t i)
    {
        return getf20(reinterpret_cast<const char *>(p), i);
    }
    GMRES_HD static void store(f20 *p, std::size_t i, double v)
    {
        setf20(reinterpret_cast<char *>(p), i, v);
    }
};

#endif // F20_HPP
