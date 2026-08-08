// f20.hpp -- 20-bit float: 1 sign / 7 exponent (bias 63) / 12 mantissa
//
// Storage: raw byte buffer. Element i occupies bytes [i*3, i*3+3), holding
// 20 payload bits + 4 unused (kept at 0). Byte order is fixed little-endian
// regardless of host, so a buffer is safe to write to disk or a socket.
//
// Range: max finite ~3.7e19, min normal ~2.2e-19, min subnormal ~5.3e-23.
// Inf, NaN, signed zero and subnormals all behave per IEEE-754.

#ifndef F20_HPP
#define F20_HPP

#include <cstdint>
#include <cstddef>
#include <cstring>

// ---------------------------------------------------------------- conversion
// These operate on the 20-bit payload held in the low bits of a uint32_t.

inline double f20_bits_to_double(std::uint32_t x) {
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

    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

// Rounds once, directly from double, round-to-nearest-even.
// Going via float would double-round: correct single rounding through an
// intermediate needs 2p+2 = 26 bits and float only has 24.
inline std::uint32_t f20_bits_from_double(double d) {
    std::uint64_t u;
    std::memcpy(&u, &d, 8);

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
    const std::uint64_t half = 1ull << (shift - 1);
    std::uint32_t       res  = std::uint32_t(man >> shift);
    if (lo > half || (lo == half && (res & 1u))) ++res;

    // res carries the implicit bit at position 12, worth one exponent step,
    // hence E-1. This also makes mantissa overflow bump the exponent for free,
    // including subnormal -> normal promotion and finite -> inf.
    const std::uint32_t base = (E > 0) ? (std::uint32_t(E - 1) << 12) : 0u;
    return (s << 19) | (base + res);
}

// ------------------------------------------------------------------- buffers
// Byte offset of element i. Allocate f20_bytes(n) chars to hold n values.

constexpr std::size_t F20_SIZE = 3;

inline std::size_t f20_bytes(std::size_t n) { return n * F20_SIZE; }

// Opaque storage tag. Exists so `f20` is nameable as a template parameter and
// so sizeof/pointer arithmetic match element indexing. Its bytes are private
// by design: the only supported access is reinterpret_cast to char* followed
// by setf20/getf20. Trivially copyable, standard layout, alignment 1.
class f20 {
    char bytes_[F20_SIZE];
};

static_assert(sizeof(f20)  == F20_SIZE, "f20 must be exactly 3 bytes");
static_assert(alignof(f20) == 1,        "f20 must not pad in arrays");

inline void setf20(char* buf, std::size_t i, double val) {
    const std::uint32_t x = f20_bits_from_double(val);
    const std::size_t   k = i * F20_SIZE;
    buf[k]     = char( x        & 0xFF);
    buf[k + 1] = char((x >>  8) & 0xFF);
    buf[k + 2] = char((x >> 16) & 0x0F);            // top 4 bits kept zero
}

// The unsigned char casts are load-bearing: char is signed on most targets,
// so a byte of 0xF0 would otherwise sign-extend to 0xFFFFFFF0 when widened.
inline double getf20(const char* buf, std::size_t i) {
    const std::size_t k = i * F20_SIZE;
    const std::uint32_t x =
          std::uint32_t(static_cast<unsigned char>(buf[k]))
        | (std::uint32_t(static_cast<unsigned char>(buf[k + 1])) << 8)
        | (std::uint32_t(static_cast<unsigned char>(buf[k + 2]) & 0x0Fu) << 16);
    return f20_bits_to_double(x);
}

// ------------------------------------------------------------------- vectors
// dst may alias a or b: each iteration touches only element i.
inline void f20_vadd(char* dst, const char* a, const char* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        setf20(dst, i, getf20(a, i) + getf20(b, i));
}

inline void f20_vscale(char* dst, const char* a, double k, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        setf20(dst, i, getf20(a, i) * k);
}

// Accumulator stays double the whole way; caller decides whether to narrow.
inline double f20_dot(const char* a, const char* b, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        acc += getf20(a, i) * getf20(b, i);
    return acc;
}

#endif // F20_HPP