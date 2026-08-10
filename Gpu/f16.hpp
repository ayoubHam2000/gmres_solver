// f16.hpp -- IEEE-754 binary16: 1 sign / 5 exponent (bias 15) / 10 mantissa.
//
// Storage: 2 bytes, naturally aligned. That is the whole reason to prefer it
// over f20 wherever its range allows: element i sits at byte 2i rather than
// 3i, so a warp reads 32 of them as 64 contiguous aligned bytes, and the
// conversion is one hardware instruction on both sides (__half on sm_53+,
// F16C vcvtph2ps/vcvtps2ph on x86) instead of a dozen integer ops.
//
// Range: max finite 65504, min normal 6.10e-5, min subnormal 5.96e-8, and
// eps = 2^-10 ~ 9.77e-4. The exponent is 5 bits against f20's 7, so f16 is
// scale-sensitive in a way f20 is not: values under ~6e-5 start losing
// precision to subnormals and under ~6e-8 flush to zero, and anything over
// 65504 becomes inf. A 2-normalized Krylov basis sits comfortably inside
// that; an unscaled right-hand side may not.
//
// Bytes are in host order rather than forced little-endian as in f20.hpp,
// because an aligned 16-bit load is the point of this format and an explicit
// byte layout would give it up. Every target that runs this -- x86, ARM, and
// every CUDA device -- is little-endian, so the two agree across the copy.

#ifndef F16_HPP
#define F16_HPP

#include "packed_storage.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

// ---------------------------------------------------------------- conversion
// Three implementations of the same function: the half intrinsics in the
// device pass, _Float16 on a host that can convert it in hardware, and the
// software path at the bottom for everyone else. All three are correctly
// rounded to nearest even, so all three produce identical bits -- which is
// what lets the host encode a buffer that the device then decodes.
//
// The host is asymmetric, for two reasons that point the same way.
//
// Decoding widens, which is exact, so any implementation gives the same answer
// and the hardware one is free to use. Encoding narrows and therefore rounds,
// and x86 has no double->half instruction: F16C only converts float<->half. So
// a hardware encode would have to go double->float->half, and that double
// rounds -- when the double sits just under a half-way point, float snaps it
// exactly onto that point and ties-to-even then breaks the wrong way. (Real
// example: 6.6152342465512817 encodes to 0x469D directly and 0x469E via float.
// The usual p >= 2q+2 guard does not save this; float's 24 bits are not
// enough.) That would put the host out of step with __double2half on the
// device, so encoding stays on the software path, which rounds once.
//
// Costwise this is the good half to accelerate anyway: the BLAS inner loops
// load far more than they store, and dot and norm2 never store at all.
// The x86 decode goes through the F16C intrinsic rather than a _Float16 cast
// because GCC folds `double(float(h))` back into one half->double conversion
// and then calls __extendhfdf2 for it -- the library call this is trying to
// avoid. _cvtsh_ss is vcvtph2ps and nothing else. On aarch64 the cast is
// already a single fcvt, so there it stays a cast.
#if defined(__F16C__)
#define F16_HOST_DECODE_F16C 1
#include <immintrin.h>
#elif defined(__FLT16_MANT_DIG__) && defined(__aarch64__)
#define F16_HOST_DECODE_FLOAT16 1
#endif

// -------- software fallback, always compiled so it can be tested directly
GMRES_HD inline double f16_bits_to_double_soft(std::uint16_t x)
{
    const std::uint32_t s = (x >> 15) & 1u;
    const std::uint32_t e = (x >> 10) & 0x1Fu;
    const std::uint32_t m =  x        & 0x3FFu;

    if (e == 0) {                                   // zero or subnormal
        const double v = double(m) * 0x1p-24;       // 2^(1 - 15 - 10)
        return s ? -v : v;
    }

    std::uint64_t u;
    if (e == 0x1F)                                  // inf / nan
        u = (std::uint64_t(s) << 63) | (0x7FFull << 52) | (std::uint64_t(m) << 42);
    else
        u = (std::uint64_t(s) << 63)
          | (std::uint64_t(e - 15 + 1023) << 52)
          | (std::uint64_t(m) << 42);

    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

// Same single-rounding structure as f20_bits_from_double, with the field
// widths of binary16.
GMRES_HD inline std::uint16_t f16_bits_from_double_soft(double d)
{
    std::uint64_t u;
    std::memcpy(&u, &d, 8);

    const std::uint32_t s = std::uint32_t(u >> 63);
    const std::int32_t  e = std::int32_t((u >> 52) & 0x7FF);
    const std::uint64_t m = u & 0xFFFFFFFFFFFFFull;

    if (e == 0x7FF)                                 // inf / nan
        return std::uint16_t((s << 15) | (0x1Fu << 10) | (m ? 0x200u : 0u));
    if (e == 0)                                     // double subnormal: ~1e-308
        return std::uint16_t(s << 15);              //   -> signed zero

    std::int32_t E = e - 1023 + 15;                 // rebias
    if (E >= 0x1F)                                  // overflow -> inf
        return std::uint16_t((s << 15) | (0x1Fu << 10));

    const std::uint64_t man = m | (1ull << 52);     // 53 bits, implicit at 52

    int shift = 42;                                 // 53 bits -> 11 bits
    if (E <= 0) { shift += 1 - E; E = 0; }          // denormalise
    if (shift > 63) return std::uint16_t(s << 15);  // underflow -> signed zero

    const std::uint64_t lo   = man & ((1ull << shift) - 1);
    const std::uint64_t halfway = 1ull << (shift - 1);
    std::uint32_t       res  = std::uint32_t(man >> shift);
    if (lo > halfway || (lo == halfway && (res & 1u))) ++res;

    // res carries the implicit bit at position 10, worth one exponent step,
    // hence E-1 -- so mantissa overflow bumps the exponent for free, including
    // subnormal -> normal promotion and finite -> inf.
    const std::uint32_t base = (E > 0) ? (std::uint32_t(E - 1) << 10) : 0u;
    return std::uint16_t((s << 15) | (base + res));
}

// -------- the path actually taken
GMRES_HD inline double f16_bits_to_double(std::uint16_t x)
{
#if defined(__CUDA_ARCH__)
    // half -> float is exact (float is wider in both range and significand),
    // and float -> double is exact, so this is the same value the software
    // path computes.
    return double(__half2float(__ushort_as_half(x)));
#elif defined(F16_HOST_DECODE_F16C)
    // vcvtph2ps, then an exact float -> double widening.
    return double(_cvtsh_ss(x));
#elif defined(F16_HOST_DECODE_FLOAT16)
    _Float16 h;
    std::memcpy(&h, &x, sizeof h);
    return double(float(h));
#else
    return f16_bits_to_double_soft(x);
#endif
}

GMRES_HD inline std::uint16_t f16_bits_from_double(double d)
{
#if defined(__CUDA_ARCH__)
    // The one place a single rounding straight from double is available in
    // hardware. See the note above for why the host cannot match it via float.
    return __half_as_ushort(__double2half(d));
#else
    return f16_bits_from_double_soft(d);
#endif
}

// -------------------------------------------------------------- storage type
struct f16 {
    std::uint16_t b;
};

static_assert(sizeof(f16) == 2, "f16 must be exactly 2 bytes");
static_assert(alignof(f16) == 2, "f16 must stay naturally aligned");

#define F16_SIZE 2

GMRES_HD inline void setf16(f16 *buf, std::size_t i, double val)
{
    buf[i].b = f16_bits_from_double(val);
}

GMRES_HD inline double getf16(const f16 *buf, std::size_t i)
{
    return f16_bits_to_double(buf[i].b);
}

// ------------------------------------------------------------------ registry
template <>
struct packed_storage<f16> : std::true_type {
    // 10 stored mantissa bits, so the step above 1.0 is 2^-10 ~ 9.77e-4.
    static constexpr double eps = 0x1p-10;

    GMRES_HD static double load(const f16 *p, std::size_t i) { return getf16(p, i); }
    GMRES_HD static void store(f16 *p, std::size_t i, double v) { setf16(p, i, v); }
};

#endif // F16_HPP
