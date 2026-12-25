#pragma once

#include <optional>
#include <string>
#include <vector>

#include "taichi/ir/offloaded_task_type.h"
#include "taichi/codegen/range_for_bounds.h"
#include "taichi/codegen/dynamic_shared_array.h"
#include "taichi/ir/type.h"
#include "taichi/ir/transforms.h"
#include "taichi/rhi/device.h"

namespace taichi::lang {

class Kernel;
class SNode;
namespace gfx {
class AotMetadataRowReader;
}

namespace spirv {

inline const char *kernel_argument_data_layout(const DeviceCapabilityConfig &caps) {
  return caps.get(DeviceCapability::spirv_has_physical_storage_buffer) ? "1b" : "1-";
}

// Shared six-u32 diagnostic record kind. BufferType::HashOverflow keeps its
// historical enum value/name for offline-cache stability, but the buffer now
// reports both sparse allocator and private call-stack failures.
enum class SparseOverflowKind : uint32_t {
  Hash = 0,
  Pointer = 1,
  Dynamic = 2,
  CallStack = 3,
};

// Exact deployment requirements for the current subgroup f16/f16/f32/f32
// non-saturating MMA intrinsic. This is not a general materialized matrix type.
struct CooperativeMatrixRequirement {
  std::uint32_t m{0}, n{0}, k{0}, subgroup_size{0};

  bool operator==(const CooperativeMatrixRequirement &other) const {
    return m == other.m && n == other.n && k == other.k &&
           subgroup_size == other.subgroup_size;
  }

  TI_IO_DEF(m, n, k, subgroup_size);
};

/**
 * Per offloaded task attributes.
 */
struct TaskAttributes {
  static constexpr int kSparseListOpNone = 0;
  static constexpr int kSparseListOpClearList = 1;
  static constexpr int kSparseListOpListgen = 2;
  static constexpr int kSparseMutationNone = -1;
  static constexpr int kSparseMutationUnknown = -2;

  enum class BufferType {
    Root,
    GlobalTmps,
    Args,
    Rets,
    ListGen,
    ExtArr,
    ArgPack,
    // B-3.a (2026-05): per-pointer-SNode allocator pool buffer. `root_id[0]`
    // carries the SNode id (or a stable allocator-pool index assigned by
    // SNodeTreeManager). Codegen will not emit this BufferType until B-3.b;
    // the value sits at the END of the enum to preserve offline-cache hash
    // stability for existing kernels (which serialize BufferType as int).
    NodeAllocatorPool,
    // H4.11: small runtime diagnostics buffer for fixed-capacity sparse SNode
    // overflow. The historical name and enum position are retained for
    // offline-cache stability.
    HashOverflow,
  };

  struct BufferInfo {
    BufferType type;
    std::vector<int> root_id{-1};  // only used if type==Root or type==ExtArr

    BufferInfo() = default;

    // NOLINTNEXTLINE(google-explicit-constructor)
    BufferInfo(BufferType buffer_type) : type(buffer_type) {
    }

    BufferInfo(BufferType buffer_type, int root_buffer_id)
        : type(buffer_type), root_id({root_buffer_id}) {
    }

    BufferInfo(BufferType buffer_type, const std::vector<int> &root_buffer_id)
        : type(buffer_type), root_id(root_buffer_id) {
    }

    bool operator==(const BufferInfo &other) const {
      if (type != other.type) {
        return false;
      }
      if (type == BufferType::Root || type == BufferType::ExtArr ||
          type == BufferType::NodeAllocatorPool) {
        return root_id == other.root_id;
      }
      return true;
    }

    TI_IO_DEF(type, root_id);
  };

  struct BufferInfoHasher {
    std::size_t operator()(const BufferInfo &buf) const {
      using std::hash;
      using std::size_t;
      using std::string;

      size_t hash_result = hash<BufferType>()(buf.type);
      for (const int &element : buf.root_id)
        hash_result ^= element;
      return hash_result;
    }
  };

  struct BufferBind {
    static constexpr uint32_t kAccessRead = 1u << 0;
    static constexpr uint32_t kAccessWrite = 1u << 1;
    static constexpr uint32_t kAccessReadWrite = kAccessRead | kAccessWrite;

    BufferInfo buffer;
    int binding{0};
    // C-2.5 (2026-05): >0 marks this binding as a chunked descriptor array
    // (single binding holds N storage buffers; emitted via
    // VulkanResourceSet::rw_buffer_array). 0 = single-buffer binding (legacy
    // path, byte-equivalent). Only meaningful when buffer.type ==
    // BufferType::NodeAllocatorPool. The runtime side enumerates chunks via
    // GfxRuntime::node_allocators_[root][sid]->chunks() at dispatch time,
    // so this number is just a signal; the actual buffers come from the
    // allocator.
    uint32_t chunk_count{0};
    // VS-2.3/G-3.1 (2026-05): conservative access metadata for deferred
    // dispatch barriers. Unknown/uninstrumented paths must leave this as
    // read-write; only proven read-only bindings may clear kAccessWrite.
    uint32_t access{kAccessReadWrite};

    bool may_write() const {
      return (access & kAccessWrite) != 0;
    }

    std::string debug_string() const;

    TI_IO_DEF(buffer, binding, chunk_count, access);
  };

  struct TextureBind {
    std::vector<int> arg_id;
    int binding{0};
    bool is_storage{false};
    int lod{0};
    bool comparison{false};
    bool uses_sampling{false};  // Fetch-only bindings ignore sampler comparison state.

    TI_IO_DEF(arg_id, binding, is_storage, lod, comparison, uses_sampling);
  };

  struct AccelerationStructureBind {
    std::vector<int> arg_id;
    int binding{0};

    TI_IO_DEF(arg_id, binding);
  };

  std::string name;
  std::string source_path;
  // Host-only stable identity, reconstructed after compile/cache load.
  std::string task_id;
  int requested_grid_dim{0};
  int requested_block_dim{0};
  bool source_block_dim_explicit{false};
  int static_shared_array_bytes{0};
  // Total number of threads to launch (i.e. threads per grid). Note that this
  // is only advisory, because eventually this number is also determined by the
  // runtime config. This works because grid strided loop is supported.
  int advisory_total_num_threads{0};
  int advisory_num_threads_per_group{0};
  std::optional<HostRangeBound> model_block_size;
  std::vector<DynamicSharedArray> model_shared_arrays;

  bool has_model_workgroup() const {
    return model_block_size.has_value() || !model_shared_arrays.empty();
  }

  bool valid_model_workgroup(uint64_t argument_bytes) const {
    if (!has_model_workgroup())
      return true;
    if (task_type != OffloadedTaskType::range_for ||
        (model_block_size && !model_block_size->valid(argument_bytes)))
      return false;
    int previous = -1;
    for (const auto &array : model_shared_arrays) {
      if (array.allocation_id <= previous || array.extents.empty() ||
          array.element_bytes <= 0 || array.element_bytes > 8 ||
          (array.element_bytes & (array.element_bytes - 1)))
        return false;
      previous = array.allocation_id;
      for (const auto &extent : array.extents)
        if (!extent.valid(argument_bytes))
          return false;
    }
    return true;
  }
  // A range task normally grid-strides over its full logical domain. Exact
  // indirect dispatch specializes it to at most one logical index per lane.
  bool one_to_one{false};
  // Final-IR proof for an unchanged ordinary grid-stride payload. Zero means
  // unqualified, not an invitation for the loader to infer eligibility.
  uint32_t device_range_dispatch_version{0};

  OffloadedTaskType task_type;

  using RangeForAttributes = RangeForBounds;
  std::vector<BufferBind> buffer_binds;
  std::vector<TextureBind> texture_binds;
  std::vector<AccelerationStructureBind> acceleration_structure_binds;
  std::vector<CooperativeMatrixRequirement> cooperative_matrix_requirements;
  // Only valid when |task_type| is range_for.
  std::optional<RangeForAttributes> range_for_attribs;
  // VS-3 (2026-05): host-side sparse listgen reuse metadata. Defaults mean
  // "not eligible" and preserve legacy launch behavior.
  int sparse_list_op{kSparseListOpNone};
  int sparse_list_snode_id{-1};
  int sparse_list_parent_snode_id{-1};
  // If may_mutate_sparse_topology is true, sparse_mutation_snode_id must be
  // either a concrete SNode id or kSparseMutationUnknown. kSparseMutationNone
  // is reserved for tasks proven not to mutate sparse topology. Keeping this
  // invariant lets GfxRuntime choose precise dirtying vs. global invalidation
  // without accidentally reusing a stale sparse list.
  bool may_mutate_sparse_topology{false};
  int sparse_mutation_snode_id{kSparseMutationNone};

  bool valid_device_range_dispatch_contract() const {
    if (device_range_dispatch_version == 0)
      return true;
    return device_range_dispatch_version == 1 &&
           task_type == OffloadedTaskType::range_for && range_for_attribs &&
           range_for_attribs->supports_device_dispatch() && !one_to_one &&
           !may_mutate_sparse_topology && !has_model_workgroup() &&
           !static_shared_array_bytes &&
           cooperative_matrix_requirements.empty() &&
           sparse_list_op == kSparseListOpNone &&
           advisory_total_num_threads > 0 && advisory_num_threads_per_group > 0;
  }

  static std::string buffers_name(BufferInfo b);

  std::string debug_string() const;

  TI_IO_DEF(name,
            requested_grid_dim,
            requested_block_dim,
            source_block_dim_explicit,
            static_shared_array_bytes,
            advisory_total_num_threads,
            advisory_num_threads_per_group,
            one_to_one,
            device_range_dispatch_version,
            task_type,
            buffer_binds,
            texture_binds,
            acceleration_structure_binds,
            range_for_attribs,
            sparse_list_op,
            sparse_list_snode_id,
            sparse_list_parent_snode_id,
            may_mutate_sparse_topology,
            sparse_mutation_snode_id,
            cooperative_matrix_requirements,
            model_block_size,
            model_shared_arrays);
};

/**
 * This class contains the attributes descriptors for both the input args and
 * the return values of a Taichi kernel.
 *
 * Note that all SPIRV tasks (shaders) belonging to the same Taichi kernel will
 * share the same kernel args (i.e. they use the same device buffer for input
 * args and return values). This is because kernel arguments is a Taichi-level
 * concept.
 *
 * Memory layout
 *
 * /---- input args ----\/---- ret vals -----\/-- extra args --\
 * +----------+---------+----------+---------+-----------------+
 * |  scalar  |  array  |  scalar  |  array  |      scalar     |
 * +----------+---------+----------+---------+-----------------+
 */
class KernelContextAttributes {
 private:
  friend class gfx::AotMetadataRowReader;

  /**
   * Attributes that are shared by the input arg and the return value.
   */
  struct AttribsBase {
    std::string name;
    // For scalar arg, this is max(stride(dt), 4)
    // For array arg, this is #elements * max(stride(dt), 4)
    // Unit: byte
    size_t stride{0};
    // Offset in the context buffer
    size_t offset_in_mem{0};
    PrimitiveTypeID dtype{PrimitiveTypeID::unknown};
    bool is_array{false};
    std::vector<int> element_shape;
    std::size_t field_dim{0};
    // Only used with textures. Sampled textures always have unknown format;
    // while RW textures always have a valid format.
    BufferFormat format{BufferFormat::unknown};
    ParameterType ptype{ParameterType::kUnknown};

    TI_IO_DEF(name,
              stride,
              offset_in_mem,
              dtype,
              is_array,
              element_shape,
              field_dim,
              format,
              ptype);
  };

 public:
  /**
   * This is mostly the same as Kernel::Arg, with device specific attributes.
   */
  struct ArgAttributes : public AttribsBase {
    // Indices of the arg value in the host `Context`.
    std::vector<int> indices;
    bool is_argpack{false};
    int texture_lod{0};

    TI_IO_DEF(name,
              stride,
              offset_in_mem,
              indices,
              dtype,
              is_array,
              is_argpack,
              element_shape,
              field_dim,
              format,
              ptype,
              texture_lod);
  };

  /**
   * This is mostly the same as Kernel::Ret, with device specific attributes.
   */
  struct RetAttributes : public AttribsBase {
    // Index of the return value in the host `Context`.
    int index{-1};

    TI_IO_DEF(name,
              stride,
              offset_in_mem,
              index,
              dtype,
              is_array,
              element_shape,
              field_dim,
              format,
              ptype);
  };

  KernelContextAttributes() = default;
  explicit KernelContextAttributes(const Kernel &kernel,
                                   const DeviceCapabilityConfig *caps);

  /**
   * Whether this kernel has any argument
   */
  inline bool has_args() const {
    return !arg_attribs_vec_.empty();
  }

  inline const std::vector<std::pair<std::vector<int>, ArgAttributes>> &args()
      const {
    return arg_attribs_vec_;
  }

  inline const ArgAttributes &arg_at(const std::vector<int> &indices) const {
    for (const auto &element : arg_attribs_vec_) {
      if (element.first == indices) {
        return element.second;
      }
    }
    TI_ERROR(fmt::format(
        "Unexpected error: ArgAttributes with indices ({}) not found.",
        fmt::join(indices, ", ")));
    return arg_attribs_vec_[0].second;
  }

  /**
   * Whether this kernel has any return value
   */
  inline bool has_rets() const {
    return !ret_attribs_vec_.empty();
  }

  inline const std::vector<RetAttributes> &rets() const {
    return ret_attribs_vec_;
  }

  /**
   * Whether this kernel has either arguments or return values.
   */
  inline bool empty() const {
    return !(has_args() || has_rets());
  }

  /**
   * Number of bytes needed by all the arguments.
   */
  inline size_t args_bytes() const {
    return args_bytes_;
  }

  /**
   * Number of bytes needed by all the return values.
   */
  inline size_t rets_bytes() const {
    return rets_bytes_;
  }

  /**
   * The type of the struct that contains all the arguments.
   */
  inline const lang::StructType *args_type() const {
    return args_type_;
  }

  /**
   * The type of the struct that contains all the return values.
   */
  inline const lang::StructType *rets_type() const {
    return rets_type_;
  }

  /**
   * Get the type of argpack by arg_id.
   */
  inline const lang::Type *argpack_type(const std::vector<int> &arg_id) const {
    for (const auto &element : argpack_types_) {
      if (element.first == arg_id) {
        return element.second;
      }
    }
    return nullptr;
  }

  /**
   * Get all argpacks.
   */
  inline const std::vector<std::pair<std::vector<int>, const Type *>> &
  argpack_types() const {
    return argpack_types_;
  }

  std::vector<std::pair<std::vector<int>, irpass::ExternalPtrAccess>>
      arr_access;
  std::vector<std::pair<std::vector<int>, irpass::ExternalPtrAccess>>
      grad_arr_access;

  // Descriptor kernels store data/gradient byte biases in the existing u32
  // pointer placeholders. Missing metadata preserves the legacy zero bias.
  bool descriptor_array_offsets{false};

  TI_IO_DEF(arg_attribs_vec_,
            ret_attribs_vec_,
            args_bytes_,
            rets_bytes_,
            arr_access,
            grad_arr_access,
            args_type_,
            rets_type_,
            argpack_types_,
            descriptor_array_offsets);

 private:
  std::vector<std::pair<std::vector<int>, ArgAttributes>> arg_attribs_vec_;
  std::vector<RetAttributes> ret_attribs_vec_;

  size_t args_bytes_{0};
  size_t rets_bytes_{0};

  const lang::StructType *args_type_{nullptr};
  const lang::StructType *rets_type_{nullptr};

  std::vector<std::pair<std::vector<int>, const Type *>> argpack_types_;
};

/**
 * Groups all the device kernels generated from a single ti.kernel.
 */
struct TaichiKernelAttributes {
  // Taichi kernel name
  std::string name;
  // Is this kernel for evaluating the constant fold result?
  bool is_jit_evaluator{false};
  // Attributes of all the tasks produced from this single Taichi kernel.
  std::vector<TaskAttributes> tasks_attribs;

  KernelContextAttributes ctx_attribs;
  std::vector<std::vector<int>> runtime_affine_arrays;

  TI_IO_DEF(name, is_jit_evaluator, tasks_attribs, ctx_attribs, runtime_affine_arrays);
};

}  // namespace spirv
}  // namespace taichi::lang
