// Included in the host runtime bitcode. Integer accesses do not consult
// sampler state. A missing scalar channel reads as (r, 0, 0, 1).
using CpuImage = taichi::lang::cpu::TextureLayout;

struct CpuLevel {
  float *data;
  int width, height, depth;
};

static inline CpuLevel cpu_level(CpuImage *image, int level) {
  if (level < 0 || level >= image->levels() ||
      (image->levels() > 1 && !(image->mips()->uploaded & (1u << level))))
    return {};
  auto *data = reinterpret_cast<char *>(image) + image->offset(level);
  return {reinterpret_cast<float *>(data), image->extent(0, level),
          image->extent(1, level), image->extent(2, level)};
}

static inline float *cpu_texel(CpuLevel view, int channels, int x, int y, int z) {
  if (x < 0 || x >= view.width || y < 0 || y >= view.height ||
      z < 0 || z >= view.depth)
    return nullptr;
  const auto index = (std::size_t(x) * view.height + y) * view.depth + z;
  return view.data + index * channels;
}

void cpu_texture_store(CpuImage *image, int x, int y, int z,
                       float r, float g, float b, float a) {
  if (image->levels() != 1)
    return;
  auto *p = cpu_texel(cpu_level(image, 0), image->channels, x, y, z);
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
  const auto *p = cpu_texel(cpu_level(image, level), image->channels, x, y, z);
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

static inline void cpu_sample_level(CpuImage *image, int level,
                                    float u, float v, float w, float *out) {
  for (int c = 0; c < 4; ++c)
    out[c] = 0.0f;
  const auto view = cpu_level(image, level);
  if (!view.data)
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
    const int n = image->extent(d, level);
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
    cpu_texture_fetch(image, lo[0], lo[1], lo[2], level, out);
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
    const auto *p = cpu_texel(view, image->channels, xyz[0], xyz[1], xyz[2]);
    for (int c = 0; c < image->channels; ++c)
      out[c] += scale * p[c];
  }
  if (image->channels == 1)
    out[3] = 1.0f;
}

void cpu_texture_sample(CpuImage *image, float u, float v, float w, float lod,
                        float *out) {
  for (int c = 0; c < 4; ++c)
    out[c] = 0.0f;
  if (image->levels() == 1) {
    if (lod == 0.0f)
      cpu_sample_level(image, 0, u, v, w, out);
    return;
  }
  if ((taichi_union_cast<uint32_t>(lod) & 0x7f800000u) == 0x7f800000u)
    return;
  const int last = image->levels() - 1;
  lod = lod < 0 ? 0 : lod > last ? float(last) : lod;
  const int lo = int(lod);
  const float weight = lod - lo;
  if (!image->mips()->linear || weight == 0) {
    cpu_sample_level(image, lo + (weight >= 0.5f), u, v, w, out);
    return;
  }
  // Only scalar 2D chains are admitted. Alpha distinguishes a missing
  // level or invalid coordinate from an actual zero-valued scalar.
  float a[4], b[4];
  cpu_sample_level(image, lo, u, v, w, a);
  cpu_sample_level(image, lo + 1, u, v, w, b);
  if (a[3] && b[3]) {
    out[0] = (1.0f - weight) * a[0] + weight * b[0];
    out[3] = 1.0f;
  }
}
