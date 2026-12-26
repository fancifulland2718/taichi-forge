#pragma once

#include <limits>
#include <utility>

#include "taichi/codegen/spirv/spirv_ir_builder.h"

namespace taichi::lang::spirv {

// GLSL.std.450 Exp and Log stop at f32. Keep the argument, range reduction
// and polynomial in binary64. Two i32 lanes suffice to inspect the exponent
// and classify exceptional inputs, even without shaderInt64.
class F64Math {
 public:
  explicit F64Math(IRBuilder &ir) : ir_(ir) {
  }

  Value exp(Value x) {
    const auto [lo, hi] = words(x);
    const auto magnitude = mask(hi, 0x7fffffff);
    // Bound the input *before* the integer conversion, including infinities
    // and both signs of NaN. The finite interval also bounds |k| by 1076.
    auto large = ir_.ge(magnitude, i(0x40900000));  // |x| >= 1024
    auto sign_limit = ir_.select(ir_.lt(hi, i(0)), f(-746), f(710));
    auto a = ir_.select(large, sign_limit, x);
    auto overflow = ir_.gt(a, f(0x1.62e42fefa39efp+9));  // log(DBL_MAX)
    auto underflow = ir_.lt(a, f(-746));
    a = ir_.select(ir_.logical_or(overflow, underflow), f(0), a);

    // x = k*ln(2) + r, |r| <= ln(2)/2. The high part has enough trailing
    // zeros for an exact product. Keep the low part out of the subtraction.
    constexpr uint32_t round_even = 2;
    auto k = ir_.call_glsl450(x.stype, round_even,
                              ir_.mul(a, f(0x1.71547652b82fep+0)));
    auto hi_product = precise(ir_.mul(k, f(0x1.62e42fee00000p-1)));
    auto lo_product = precise(ir_.mul(k, f(0x1.a39ef35793c76p-33)));
    auto r = precise(ir_.sub(precise(ir_.sub(a, hi_product)), lo_product));

    // Degree 14 Taylor polynomial, truncation below 2e-19 on this interval.
    double factorial = 87178291200.0;  // 14!
    auto p = f(1 / factorial);
    for (int j = 14; j >= 1; --j) {
      factorial /= j;
      p = ir_.add(f(1 / factorial), ir_.mul(r, p));
    }

    // Both factors are normal powers of two, even at k = 1024 or -1075.
    auto n = ir_.cast(ir_.i32_type(), k);
    auto half = ir_.make_value(spv::OpShiftRightArithmetic, n.stype, n, i(1));
    auto scaled = precise(ir_.mul(p, pow2(half)));
    auto result = precise(ir_.mul(scaled, pow2(ir_.sub(n, half))));
    result = ir_.select(underflow, f(0), result);
    result = ir_.select(overflow, f(infinity), result);
    return ir_.select(is_nan(magnitude, lo), f(nan_value), result);
  }

  Value log(Value x) {
    const auto [lo, hi] = words(x);
    const auto magnitude = mask(hi, 0x7fffffff);
    auto zero = ir_.logical_and(ir_.eq(magnitude, i(0)), ir_.eq(lo, i(0)));
    auto special = ir_.ge(magnitude, i(0x7ff00000));
    auto negative = ir_.lt(hi, i(0));
    auto invalid = ir_.logical_or(negative, special);

    // For a subnormal fraction b, form (1+b)-1 using only normal operands
    // and compensate for the missing exponent below. Never divide by zero
    // or perform arithmetic on infinity/NaN, even in unselected branches.
    auto subnormal = ir_.lt(magnitude, i(0x00100000));
    auto normalized = ir_.sub(mantissa(lo, hi), f(1));
    auto a = ir_.select(subnormal, normalized, x);
    a = ir_.select(ir_.logical_or(invalid, zero), f(1), a);
    const auto [low, high] = words(a);
    auto exponent = ir_.make_value(spv::OpShiftRightLogical, high.stype,
                                   high, i(20));
    auto k = ir_.sub(exponent, ir_.select(subnormal, i(2045), i(1023)));
    auto m = mantissa(low, high);
    // Center around 1 so log(1 +/- epsilon) has k=0 and no cancellation.
    auto upper = ir_.gt(m, f(0x1.6a09e667f3bcdp+0));  // sqrt(2)
    m = ir_.select(upper, ir_.mul(m, f(0.5)), m);
    k = ir_.add(k, ir_.select(upper, i(1), i(0)));

    // log(m) = 2 atanh(t), |t| <= 0.172. Sum through t^21.
    auto t = ir_.div(ir_.sub(m, f(1)), ir_.add(m, f(1)));
    auto t2 = ir_.mul(t, t);
    auto p = f(1.0 / 21);
    for (int j = 19; j >= 1; j -= 2) {
      p = ir_.add(f(1.0 / j), ir_.mul(t2, p));
    }
    auto offset = ir_.mul(ir_.cast(x.stype, k), f(0x1.62e42fefa39efp-1));
    auto result = ir_.add(offset, ir_.mul(ir_.add(t, t), p));
    auto domain = ir_.logical_or(negative, is_nan(magnitude, lo));
    result = ir_.select(special, f(infinity), result);
    result = ir_.select(domain, f(nan_value), result);
    return ir_.select(zero, f(-infinity), result);
  }

 private:
  static constexpr double infinity = std::numeric_limits<double>::infinity();
  static constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
  IRBuilder &ir_;

  Value precise(Value v) {
    ir_.decorate(spv::OpDecorate, v, spv::DecorationNoContraction);
    return v;
  }

  Value f(double value) {
    return ir_.float_immediate_number(ir_.f64_type(), value, true);
  }

  Value i(int value) {
    return ir_.int_immediate_number(ir_.i32_type(), value, true);
  }

  Value mask(Value word, int bits) {
    return ir_.make_value(spv::OpBitwiseAnd, word.stype, word, i(bits));
  }

  std::pair<Value, Value> words(Value x) {
    auto v = ir_.make_value(spv::OpBitcast, ir_.v2_int_type(), x);
    return {ir_.make_value(spv::OpCompositeExtract, ir_.i32_type(), v, 0),
            ir_.make_value(spv::OpCompositeExtract, ir_.i32_type(), v, 1)};
  }

  Value pack(Value lo, Value hi) {
    auto v = ir_.make_value(spv::OpCompositeConstruct, ir_.v2_int_type(), lo, hi);
    return ir_.make_value(spv::OpBitcast, ir_.f64_type(), v);
  }

  Value mantissa(Value lo, Value hi) {
    return pack(lo, ir_.add(mask(hi, 0x000fffff), i(0x3ff00000)));
  }

  Value pow2(Value k) {
    auto hi = ir_.make_value(spv::OpShiftLeftLogical, k.stype,
                             ir_.add(k, i(1023)), i(20));
    return pack(i(0), hi);
  }

  Value is_nan(Value magnitude, Value lo) {
    auto inf = i(0x7ff00000);
    return ir_.logical_or(ir_.gt(magnitude, inf),
                          ir_.logical_and(ir_.eq(magnitude, inf),
                                          ir_.ne(lo, i(0))));
  }
};

}  // namespace taichi::lang::spirv
