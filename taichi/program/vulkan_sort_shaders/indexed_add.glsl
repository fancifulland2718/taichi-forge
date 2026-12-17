#ifndef VALUE_KIND
#define VALUE_KIND 0
#endif

#if VALUE_KIND == 1
#ifndef F32_CAS
#extension GL_EXT_shader_atomic_float : require
#endif
#define VALUE_T float
#elif VALUE_KIND == 2
#define VALUE_T uint
#elif VALUE_KIND == 3
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
#define VALUE_T uint64_t
#elif VALUE_KIND == 4
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
#define VALUE_T int64_t
#elif VALUE_KIND == 5
#extension GL_ARB_gpu_shader_fp64 : require
#extension GL_EXT_shader_atomic_float : require
#define VALUE_T double
#else
#define VALUE_T int
#endif

// Scatter-add and grouped sum share the destination ABI. Resolve the f32
// implementation at pipeline creation, without changing the dispatch.
layout(set = 0, binding = 2, std430) buffer Output {
#ifdef F32_CAS
  uint data[];
#else
  VALUE_T data[];
#endif
} output_buf;

void indexed_add(uint index, VALUE_T value) {
#ifdef F32_CAS
  // All accesses are atomic. Compare the bits so NaN cannot prevent progress.
  uint old = atomicAdd(output_buf.data[index], 0u);
  for (;;) {
    uint sum = floatBitsToUint(uintBitsToFloat(old) + value);
    uint seen = atomicCompSwap(output_buf.data[index], old, sum);
    if (seen == old) {
      break;
    }
    old = seen;
  }
#else
  atomicAdd(output_buf.data[index], value);
#endif
}
