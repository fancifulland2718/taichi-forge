#if TI_FORGE_OPTIX_TRANSFORM_PACK

struct OptixInstanceWire {
  float transform[12];
  unsigned int instance_id;
  unsigned int sbt_offset;
  unsigned int visibility_mask;
  unsigned int flags;
  unsigned long long traversable;
  unsigned int pad[2];
};

static_assert(sizeof(OptixInstanceWire) == 80,
              "OptixInstance wire layout must remain 80 bytes");

extern "C" __global__ void forge_pack_instance_transforms(
    const float *transforms,
    unsigned int instance_count,
    OptixInstanceWire *instances) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= instance_count) {
    return;
  }
  const float *source = transforms + 12u * index;
  float *destination = instances[index].transform;
#pragma unroll
  for (unsigned int word = 0; word < 12; ++word) {
    destination[word] = source[word];
  }
}

#else

#include <optix.h>
#include <optix_device.h>

// Dense field subranges can be word-aligned without float4 alignment. Keep
// this wire layout at four-byte alignment; no packing allocation is required.
struct PackedFloat4 {
  float x, y, z, w;
  PackedFloat4() = default;
  __device__ PackedFloat4(float4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {
  }
};
struct PackedUint4 {
  unsigned int x, y, z, w;
  PackedUint4() = default;
  __device__ PackedUint4(uint4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {
  }
};
struct RayRecord {
  PackedFloat4 origin_tmin;
  PackedFloat4 direction_tmax;
};

struct HitRecord {
  PackedFloat4 value;
};

struct LaunchParams {
  const RayRecord *rays;
  HitRecord *hits;
  OptixTraversableHandle traversable;
  PackedUint4 *hit_indices;
#if TI_FORGE_OPTIX_TYPED >= 2
  const struct AlphaMask *masks;
  unsigned int any_hit;
  unsigned int flags;
#if TI_FORGE_OPTIX_TYPED == 3
  const struct FaceRule *faces;
  unsigned long long face_reserved;
#endif
#endif
};

#if TI_FORGE_OPTIX_TYPED >= 2
struct AlphaMask {
  const float *uvs;
  const unsigned int *indices;
  cudaTextureObject_t texture;
  float cutoff;
  unsigned int channel;
};
static_assert(sizeof(AlphaMask) == 32, "Alpha-mask wire layout changed");
#if TI_FORGE_OPTIX_TYPED == 3
struct FaceRule {
  const unsigned int *primitives;
  unsigned int mode;
  unsigned int reserved;
};
static_assert(sizeof(FaceRule) == 16, "Face-rule wire layout changed");
static_assert(sizeof(LaunchParams) == 64, "Face launch wire layout changed");
#else
static_assert(sizeof(LaunchParams) == 48, "Alpha launch wire layout changed");
#endif
#endif

extern "C" {
__constant__ LaunchParams params;
}

extern "C" __global__ void __miss__forge_batch_ray() {
#if TI_FORGE_OPTIX_TYPED >= 2
  if (params.flags & 1u) {
    optixSetPayload_0(0u);
  }
#endif
}

#if !TI_FORGE_OPTIX_TYPED
extern "C" __global__ void __raygen__forge_batch_ray() {
  const unsigned int index = optixGetLaunchIndex().x;
  const RayRecord ray = params.rays[index];
  unsigned int t_bits = __float_as_uint(-1.0f);
  unsigned int primitive = __float_as_uint(-1.0f);
  unsigned int instance = __float_as_uint(-1.0f);
  unsigned int hit = 0;
  optixTrace(
      params.traversable,
      make_float3(ray.origin_tmin.x, ray.origin_tmin.y, ray.origin_tmin.z),
      make_float3(ray.direction_tmax.x, ray.direction_tmax.y,
                  ray.direction_tmax.z),
      ray.origin_tmin.w, ray.direction_tmax.w, 0.0f, OptixVisibilityMask(0xff),
      OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, t_bits, primitive, instance, hit);
  params.hits[index].value =
      make_float4(__uint_as_float(t_bits), __uint_as_float(primitive),
                  __uint_as_float(instance), __uint_as_float(hit));
}

extern "C" __global__ void __closesthit__forge_batch_ray() {
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_1(__float_as_uint(float(optixGetPrimitiveIndex())));
  optixSetPayload_2(__float_as_uint(float(optixGetInstanceId())));
  optixSetPayload_3(__float_as_uint(1.0f));
}

#else
extern "C" __global__ void __raygen__forge_batch_ray_typed() {
  const unsigned int index = optixGetLaunchIndex().x;
  const RayRecord ray = params.rays[index];
#if TI_FORGE_OPTIX_TYPED >= 2
  if (params.flags & 1u) {
    // Visibility needs no distance, indices, barycentrics or closest-hit shader.
    unsigned int occluded = 1;
    unsigned int flags = OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                         OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT;
#if TI_FORGE_OPTIX_TYPED == 3
    // Face filtering must run even for opaque instances/geometries.
    flags |= OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
#else
    if (!params.masks) flags |= OPTIX_RAY_FLAG_DISABLE_ANYHIT;
#endif
    optixTrace(params.traversable,
               make_float3(ray.origin_tmin.x, ray.origin_tmin.y, ray.origin_tmin.z),
               make_float3(ray.direction_tmax.x, ray.direction_tmax.y, ray.direction_tmax.z),
               ray.origin_tmin.w, ray.direction_tmax.w, 0.0f, OptixVisibilityMask(0xff),
               flags, 0, 1, 0, occluded);
    reinterpret_cast<unsigned int *>(params.hits)[index] = occluded;
    return;
  }
#endif
  unsigned int t = __float_as_uint(-1.0f);
  unsigned int primitive = ~0u, instance = ~0u, custom = ~0u;
  unsigned int u = 0, v = 0, hit = 0;
  unsigned int flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT;
#if TI_FORGE_OPTIX_TYPED >= 2
  // The IAS decides which instances need filtering. Opaque rays above still
  // override that state; alpha rays must not force opaque instances into AH.
#if TI_FORGE_OPTIX_TYPED == 3
  flags = OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
#else
  flags = OPTIX_RAY_FLAG_NONE;
#endif
  if (params.any_hit) {
    flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  }
#endif
  optixTrace(
      params.traversable,
      make_float3(ray.origin_tmin.x, ray.origin_tmin.y, ray.origin_tmin.z),
      make_float3(ray.direction_tmax.x, ray.direction_tmax.y,
                  ray.direction_tmax.z),
      ray.origin_tmin.w, ray.direction_tmax.w, 0.0f, OptixVisibilityMask(0xff),
      flags, 0, 1, 0, t, primitive, instance, custom, u,
      v, hit);
  params.hits[index].value = make_float4(__uint_as_float(t), __uint_as_float(u),
                                         __uint_as_float(v), 0.0f);
  params.hit_indices[index] = make_uint4(primitive, instance, custom, hit);
}

extern "C" __global__ void __closesthit__forge_batch_ray_typed() {
  const float2 barycentrics = optixGetTriangleBarycentrics();
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_1(optixGetPrimitiveIndex());
  optixSetPayload_2(optixGetInstanceIndex());
  optixSetPayload_3(optixGetInstanceId());
  optixSetPayload_4(__float_as_uint(barycentrics.x));
  optixSetPayload_5(__float_as_uint(barycentrics.y));
  optixSetPayload_6(1u);
}

#if TI_FORGE_OPTIX_TYPED >= 2
extern "C" __global__ void __anyhit__forge_alpha_mask() {
#if TI_FORGE_OPTIX_TYPED == 3
  const FaceRule rule = params.faces[optixGetInstanceIndex()];
  const unsigned int mode =
      rule.mode == 2 ? rule.primitives[optixGetPrimitiveIndex()] : rule.mode;
  if (mode != 0) {
    // OptiX's hit kind uses object-space winding. Mirroring reverses the
    // winding of the transformed vertices, so apply the transform parity.
    bool front = optixIsTriangleFrontFaceHit();
    float m[12];
    optixGetObjectToWorldTransformMatrix(m);
    // Double intermediates avoid overflow/underflow of products of finite
    // f32 transform coefficients when determining orientation parity.
    const double a = m[0], b = m[1], c = m[2];
    const double d = m[4], e = m[5], f = m[6];
    const double g = m[8], h = m[9], i = m[10];
    const double determinant =
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (determinant < 0.0f)
      front = !front;
    if (!front) {
      optixIgnoreIntersection();
      return;
    }
  }
#endif
  if (!params.masks)
    return;
  const unsigned int instance = optixGetInstanceIndex();
  const AlphaMask mask = params.masks[instance];
  if (!mask.texture) {
    return;
  }
  const unsigned int *triangle = mask.indices + 3u * optixGetPrimitiveIndex();
  const float *a = mask.uvs + 2u * triangle[0];
  const float *b = mask.uvs + 2u * triangle[1];
  const float *c = mask.uvs + 2u * triangle[2];
  const float2 bary = optixGetTriangleBarycentrics();
  const float w = 1.0f - bary.x - bary.y;
  const float u = w * a[0] + bary.x * b[0] + bary.y * c[0];
  const float v = w * a[1] + bary.x * b[1] + bary.y * c[1];
  // Match Forge Texture.sample_lod: logical axis 0 is the outer array axis,
  // while CUDA's texture x coordinate addresses the innermost array axis.
  const unsigned int lod_count = params.flags >> 1;
  const float lod = lod_count
      ? reinterpret_cast<const float *>(params.masks + lod_count)[instance]
      : 0.0f;
  const float4 sample = tex2DLod<float4>(mask.texture, v, u, lod);
  const float alpha = mask.channel == 0 ? sample.x :
                      mask.channel == 1 ? sample.y :
                      mask.channel == 2 ? sample.z : sample.w;
  if (!(alpha >= mask.cutoff)) {
    optixIgnoreIntersection();
  }
}
#endif
#endif

#endif  // TI_FORGE_OPTIX_TRANSFORM_PACK
