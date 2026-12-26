// Included in the host runtime bitcode. Integer accesses do not consult
// sampler state. A missing scalar channel reads as (r, 0, 0, 1).
using CpuImage = taichi::lang::cpu::TextureLayout;

static inline float *cpu_texel(CpuImage *image, int x, int y, int z) {
  const auto *n = image->extent;
  if (x < 0 || x >= n[0] || y < 0 || y >= n[1] || z < 0 || z >= n[2])
    return nullptr;
  // The full allocation product was checked when the image was created.
  const auto index = (std::size_t(x) * n[1] + y) * n[2] + z;
  return reinterpret_cast<float *>(image + 1) + index * image->channels;
}

void cpu_texture_store(CpuImage *image, int x, int y, int z,
                       float r, float g, float b, float a) {
  auto *p = cpu_texel(image, x, y, z);
  if (!p)
    return;
  p[0] = r;
  if (image->channels == 4) {
    p[1] = g;
    p[2] = b;
    p[3] = a;
  }
}

void cpu_texture_fetch(CpuImage *image, int x, int y, int z, int level,
                       float *out) {
  const auto *p = level == 0 ? cpu_texel(image, x, y, z) : nullptr;
  out[0] = p ? p[0] : 0.0f;
  out[1] = p && image->channels == 4 ? p[1] : 0.0f;
  out[2] = p && image->channels == 4 ? p[2] : 0.0f;
  out[3] = !p ? 0.0f : image->channels == 4 ? p[3] : 1.0f;
}

static inline int cpu_texture_address(int64_t i, int n, bool clamp) {
  // Reduction in normalized space leaves at most one tap beyond either edge.
  if (i < 0)
    return clamp ? 0 : n - 1;
  if (i >= n)
    return clamp ? n - 1 : 0;
  return int(i);
}

void cpu_texture_sample(CpuImage *image, float u, float v, float w, float lod,
                        float *out) {
  for (int c = 0; c < 4; ++c)
    out[c] = 0.0f;
  if (lod != 0.0f)
    return;

  const float coords[] = {u, v, w};
  int lo[3] = {}, hi[3] = {};
  float weight[3] = {};
  for (int d = 0; d < image->dimensions; ++d) {
    // Reject non-finite coordinates before integer conversion. Reduce even
    // very large finite f32 values before scaling by the signed i32 extent.
    if ((taichi_union_cast<uint32_t>(coords[d]) & 0x7f800000u) == 0x7f800000u)
      return;
    double t = coords[d];
    const bool clamp = (image->clamp_mask & (1 << d)) != 0;
    t = clamp ? (t < 0 ? 0 : t > 1 ? 1 : t) : t - __builtin_floor(t);
    const int n = image->extent[d];
    const double pos = t * n - (image->linear ? 0.5 : 0.0);
    const int64_t base = int64_t(__builtin_floor(pos));
    // For a tiny negative repeat coordinate, 1 + t can round to 1.
    // The nearest texel still lies just inside the final interval.
    lo[d] = !image->linear && base == n ? n - 1
                                         : cpu_texture_address(base, n, clamp);
    hi[d] = cpu_texture_address(base + 1, n, clamp);
    weight[d] = float(pos - base);
  }
  if (!image->linear) {
    cpu_texture_fetch(image, lo[0], lo[1], lo[2], 0, out);
    return;
  }

  // A zero-weight neighbor cannot contribute (including a NaN or infinity).
  for (int tap = 0; tap < (1 << image->dimensions); ++tap) {
    float scale = 1.0f;
    int xyz[3] = {};
    for (int d = 0; d < image->dimensions; ++d) {
      const bool upper = (tap & (1 << d)) != 0;
      xyz[d] = upper ? hi[d] : lo[d];
      scale *= upper ? weight[d] : 1.0f - weight[d];
    }
    if (scale == 0.0f)
      continue;
    const auto *p = cpu_texel(image, xyz[0], xyz[1], xyz[2]);
    for (int c = 0; c < image->channels; ++c)
      out[c] += scale * p[c];
  }
  if (image->channels == 1)
    out[3] = 1.0f;
}
