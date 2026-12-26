#pragma once

#include <limits>
#include <utility>
#include <vector>

#include "taichi/codegen/spirv/spirv_ir_builder.h"

namespace taichi::lang::spirv {

// These GLSL.std.450 functions stop at f32. Keep inputs, range reduction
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

  Value atan2(Value y, Value x) {
    const auto [xl, xh] = words(x);
    const auto [yl, yh] = words(y);
    auto xm = mask(xh, 0x7fffffff);
    auto ym = mask(yh, 0x7fffffff);
    auto special = i(0x7ff00000);
    auto x_inf = ir_.ge(xm, special);
    auto y_inf = ir_.ge(ym, special);
    auto nonfinite = ir_.logical_or(x_inf, y_inf);
    auto nan = ir_.logical_or(is_nan(xm, xl), is_nan(ym, yl));

    // Take the smaller/larger ratio, never y/x directly. A common power
    // of two keeps the divisor in normal range even for extreme pairs.
    auto largest = ir_.select(ir_.gt(xm, ym), xm, ym);
    // Never scale the larger component below one. Otherwise the smaller
    // one could underflow even when the final angle is normal.
    auto tiny = ir_.lt(largest, i(0x3ff00000));  // max < 1
    auto huge = ir_.ge(largest, i(0x5ff00000));  // max >= 2^512
    auto ax = scaled_magnitude(xl, xm, tiny, huge);
    auto ay = scaled_magnitude(yl, ym, tiny, huge);
    ax = ir_.select(nonfinite, ir_.select(x_inf, f(1), f(0)), ax);
    ay = ir_.select(nonfinite, ir_.select(y_inf, f(1), f(0)), ay);
    auto steep = ir_.gt(ay, ax);
    auto divisor = ir_.select(steep, ay, ax);
    divisor = ir_.select(ir_.eq(divisor, f(0)), f(1), divisor);
    auto ratio = ir_.div(ir_.select(steep, ax, ay), divisor);

    // Rotate the upper octant by pi/4. On |t| <= tan(pi/8) the alternating
    // atan series through degree 39 has truncation error below 5e-18.
    auto rotate = ir_.gt(ratio, f(0x1.a827999fcef32p-2));
    auto delta = ir_.div(ir_.sub(ratio, f(1)), ir_.add(ratio, f(1)));
    auto t = ir_.select(rotate, delta, ratio);
    auto t2 = ir_.mul(t, t);
    auto p = f(1.0 / 39);
    for (int j = 37; j >= 1; j -= 2) {
      p = ir_.sub(f(1.0 / j), ir_.mul(t2, p));
    }
    auto angle = ir_.mul(t, p);
    angle = ir_.select(rotate, ir_.add(f(pi / 4), angle), angle);
    angle = ir_.select(steep, ir_.sub(f(pi / 2), angle), angle);
    // Inspect sign bits so +/-0 determine the branch even at the origin.
    angle = ir_.select(ir_.lt(xh, i(0)), ir_.sub(f(pi), angle), angle);
    angle = negate_if(ir_.lt(yh, i(0)), angle);
    return ir_.select(nan, f(nan_value), angle);
  }

  Value trig(Value x, bool cosine) {
    const auto [lo, hi] = words(x);
    auto magnitude = mask(hi, 0x7fffffff);
    auto invalid = ir_.ge(magnitude, i(0x7ff00000));
    auto near_zero = ir_.lt(magnitude, i(0x3fe00000));  // |x| < 0.5
    auto a = pack(lo, magnitude);
    auto safe = ir_.select(ir_.logical_or(invalid, near_zero), f(1), a);
    auto [quadrant, residual] = reduce_angle(safe);
    auto r = ir_.select(near_zero, a, residual);
    auto q = ir_.select(near_zero, i(0), quadrant);
    if (cosine) {
      q = ir_.add(q, i(1));
    }
    // |r| <= pi/4 + 2^-21. Evaluate sin and cos together, then rotate.
    auto z = ir_.mul(r, r);
    auto s = f(1);
    auto c = f(1);
    for (int j = 16; j >= 2; j -= 2) {
      s = ir_.sub(f(1), ir_.mul(ir_.mul(z, s), f(1.0 / (j * (j + 1)))));
      c = ir_.sub(f(1), ir_.mul(ir_.mul(z, c), f(1.0 / (j * (j - 1)))));
    }
    auto value = ir_.select(ir_.eq(mask(q, 1), i(0)), ir_.mul(r, s), c);
    value = negate_if(ir_.ne(mask(q, 2), i(0)), value);
    if (!cosine) {
      value = negate_if(ir_.lt(hi, i(0)), value);
      // Preserve signed zero and the bits of tiny inputs.
      value = ir_.select(ir_.lt(magnitude, i(0x3e400000)), x, value);
    }
    return ir_.select(invalid, f(nan_value), value);
  }

 private:
  static constexpr double pi = 0x1.921fb54442d18p+1;

  Value floor_value(Value x) {
    constexpr uint32_t floor_op = 8;
    return ir_.call_glsl450(x.stype, floor_op, x);
  }

  // One read-only table per module. These are the first 50 base-2^24
  // fractional digits of 2/pi, preceded by three zero digits for padding.
  Value two_over_pi() {
    constexpr auto name = "f64_math.two_over_pi";
    if (ir_.check_value_existence(name)) {
      return ir_.query_value(name);
    }
    constexpr int digits[] = {
        0, 0, 0, 0xa2f983, 0x6e4e44, 0x1529fc,
        0x2757d1, 0xf534dd, 0xc0db62, 0x95993c, 0x439041, 0xfe5163,
        0xabdebb, 0xc561b7, 0x246e3a, 0x424dd2, 0xe00649, 0x2eea09,
        0xd1921c, 0xfe1deb, 0x1cb129, 0xa73ee8, 0x8235f5, 0x2ebb44,
        0x84e99c, 0x7026b4, 0x5f7e41, 0x3991d6, 0x398353, 0x39f49c,
        0x845f8b, 0xbdf928, 0x3b1ff8, 0x97ffde, 0x05980f, 0xef2f11,
        0x8b5a0a, 0x6d1f6d, 0x367ecf, 0x27cb09, 0xb74f46, 0x3f669e,
        0x5fea2d, 0x7527ba, 0xc7ebe5, 0xf17b3d, 0x0739f7, 0x8a5292,
        0xea6bfb, 0x5fb11f, 0x8d5d08, 0x560330, 0x46fc7b,
    };
    std::vector<Value> data;
    for (int digit : digits) {
      data.push_back(i(digit));
    }
    auto length = i(static_cast<int>(data.size()));
    auto type = ir_.workgroup_array_type(ir_.i32_type(), length);
    auto init = ir_.new_value(type, ValueKind::kConstant);
    ir_.declare_global(spv::OpConstantComposite, type, init, data);
    auto ptr = ir_.get_pointer_type(type, spv::StorageClassPrivate);
    auto table = ir_.new_value(ptr, ValueKind::kVariablePtr);
    ir_.declare_global(spv::OpVariable, ptr, table, spv::StorageClassPrivate,
                       init);
    ir_.global_values.push_back(table);
    ir_.register_value(name, table);
    return table;
  }

  // Payne-Hanek reduction for positive normal a >= 0.5. Return the quadrant
  // and a residual in radians. Never convert a full turn count to integer.
  std::pair<Value, Value> reduce_angle(Value a) {
    const auto [lo, hi] = words(a);
    auto biased = ir_.make_value(spv::OpShiftRightLogical, hi.stype, hi, i(20));
    // a/(2*pi) = M * 2^(e-54) * (2/pi), M the 53-bit significand.
    // Discard whole turns. With three padding digits the window starts at
    // floor((e-54+72)/24) in [0,43], including the largest finite double.
    auto offset = ir_.sub(biased, i(1023 - 18));
    auto start = ir_.div(offset, i(24));
    auto shift = ir_.sub(offset, ir_.mul(start, i(24)));
    auto table = two_over_pi();
    auto ptr = ir_.get_pointer_type(ir_.i32_type(), spv::StorageClassPrivate);
    Value digits[10];
    for (int j = 0; j < 10; ++j) {
      auto p = ir_.make_value(spv::OpAccessChain, ptr, table,
                              ir_.add(start, i(j)));
      auto digit = ir_.make_value(spv::OpLoad, ir_.i32_type(), p);
      digits[j] = ir_.cast(a.stype, digit);
    }

    // M in three limbs of 5, 24 and 24 bits. All partial products and
    // carries fit exactly in f64. Propagate from the least significant
    // digit so that a residual near an axis keeps its low bits.
    auto top = ir_.mul(mantissa(lo, hi), f(16));
    auto high = floor_value(top);
    auto mid = ir_.mul(ir_.sub(top, high), f(0x1p24));
    auto middle = floor_value(mid);
    auto low = ir_.mul(ir_.sub(mid, middle), f(0x1p24));
    Value part[8];
    auto carry = f(0);
    for (int j = 7; j >= 0; --j) {
      auto sum = ir_.add(carry, ir_.mul(low, digits[j]));
      sum = ir_.add(sum, ir_.mul(middle, digits[j + 1]));
      sum = ir_.add(sum, ir_.mul(high, digits[j + 2]));
      carry = floor_value(ir_.mul(sum, f(0x1p-24)));
      part[j] = precise(ir_.sub(sum, ir_.mul(carry, f(0x1p24))));
    }

    // Two digits suffice to choose a nearby quarter turn (at most 2^25).
    // Subtract it before adding the tail to avoid losing a small remainder.
    auto scale = pow2(ir_.sub(shift, i(22)));
    auto leading = ir_.add(part[0], ir_.mul(part[1], f(0x1p-24)));
    auto head = precise(ir_.mul(scale, leading));
    constexpr uint32_t round_even = 2;
    auto n = ir_.call_glsl450(a.stype, round_even, head);
    // For a negative remainder complement the tail before rounding it to
    // f64. This avoids cancellation at e.g. the binary64 value of pi.
    auto below = ir_.lt(head, n);
    auto unit = ir_.select(below, ir_.mul(scale, f(0x1p-24)), f(0));
    auto coarse = precise(ir_.add(precise(ir_.sub(head, n)), unit));
    auto borrow = ir_.select(below, f(0x1p24 - 1), f(0));
    auto tail = ir_.sub(part[7], ir_.select(below, f(0x1p24), f(0)));
    for (int j = 6; j >= 2; --j) {
      auto digit = precise(ir_.sub(part[j], borrow));
      tail = precise(ir_.add(digit, ir_.mul(tail, f(0x1p-24))));
    }
    tail = precise(ir_.mul(tail, ir_.mul(scale, f(0x1p-48))));
    auto fraction = precise(ir_.add(coarse, tail));
    return {mask(ir_.cast(ir_.i32_type(), n), 3), ir_.mul(fraction, f(pi / 2))};
  }

  Value negate_if(Value condition, Value x) {
    return ir_.select(condition, ir_.make_value(spv::OpFNegate, x.stype, x), x);
  }

  // Normalize tiny pairs before division. Construct the scaled subnormal
  // fraction from its raw bits, without first multiplying a denormal.
  Value scaled_magnitude(Value lo, Value magnitude, Value tiny, Value huge) {
    auto value = pack(lo, magnitude);
    value = ir_.select(ir_.ge(magnitude, i(0x7ff00000)), f(0), value);
    auto scale = ir_.select(tiny, f(0x1p600),
                            ir_.select(huge, f(0x1p-512), f(1)));
    auto sub = ir_.lt(magnitude, i(0x00100000));
    auto normalized = ir_.mul(ir_.sub(mantissa(lo, magnitude), f(1)), f(0x1p-422));
    return ir_.select(ir_.logical_and(tiny, sub), normalized, ir_.mul(value, scale));
  }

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
