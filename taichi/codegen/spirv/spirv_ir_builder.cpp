#include "taichi/codegen/spirv/spirv_ir_builder.h"
#include "taichi/program/texture.h"
#include "taichi/rhi/dx/dx_device.h"
#include "fp16.h"

namespace taichi::lang {

namespace spirv {

using cap = DeviceCapability;

namespace {

bool storage_image_format_requires_extended_capability(BufferFormat format) {
  switch (format) {
    case BufferFormat::r8:
    case BufferFormat::rg8:
    case BufferFormat::r8u:
    case BufferFormat::rg8u:
    case BufferFormat::r8i:
    case BufferFormat::rg8i:
    case BufferFormat::r16:
    case BufferFormat::rg16:
    case BufferFormat::rgba16:
    case BufferFormat::r16u:
    case BufferFormat::rg16u:
    case BufferFormat::r16i:
    case BufferFormat::rg16i:
    case BufferFormat::r16f:
    case BufferFormat::rg16f:
    case BufferFormat::rg32u:
    case BufferFormat::rg32i:
    case BufferFormat::rg32f:
      return true;
    default:
      return false;
  }
}

}  // namespace

void IRBuilder::init_header() {
  TI_ASSERT(header_.size() == 0U);
  header_.push_back(spv::MagicNumber);

  header_.push_back(caps_->get(cap::spirv_version));

  TI_TRACE("SPIR-V Version {}", caps_->get(cap::spirv_version));

  // generator: set to 0, unknown
  header_.push_back(0U);
  // Bound: set during Finalize
  header_.push_back(0U);
  // Schema: reserved
  header_.push_back(0U);

  // capability
  ib_.begin(spv::OpCapability).add(spv::CapabilityShader).commit(&header_);

  if (caps_->get(cap::spirv_has_atomic_float64_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float64_add)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat64AddEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float16_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float16_add)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat16AddEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float_add)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat32AddEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float_minmax)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat32MinMaxEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float64_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float64_minmax)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat64MinMaxEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float16_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float16_minmax)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityAtomicFloat16MinMaxEXT)
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_variable_ptr)) {
    /*
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityVariablePointers)
        .commit(&header_);
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityVariablePointersStorageBuffer)
        .commit(&header_);
        */
  }

  if (caps_->get(cap::spirv_has_int8)) {
    ib_.begin(spv::OpCapability).add(spv::CapabilityInt8).commit(&header_);
  }
  if (caps_->get(cap::spirv_has_int16)) {
    ib_.begin(spv::OpCapability).add(spv::CapabilityInt16).commit(&header_);
  }
  if (caps_->get(cap::spirv_has_int8_storage)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityUniformAndStorageBuffer8BitAccess)
        .commit(&header_);
  }
  if (caps_->get(cap::spirv_has_int16_storage)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityUniformAndStorageBuffer16BitAccess)
        .commit(&header_);
  }
  if (caps_->get(cap::spirv_has_int64)) {
    ib_.begin(spv::OpCapability).add(spv::CapabilityInt64).commit(&header_);
  }
  if (caps_->get(cap::spirv_has_float16)) {
    ib_.begin(spv::OpCapability).add(spv::CapabilityFloat16).commit(&header_);
  }
  if (caps_->get(cap::spirv_has_float64)) {
    ib_.begin(spv::OpCapability).add(spv::CapabilityFloat64).commit(&header_);
  }
  if (caps_->get(cap::spirv_has_physical_storage_buffer)) {
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityPhysicalStorageBufferAddresses)
        .commit(&header_);
  }

  // §16.12 (S2, 2026-05-05): when the device supports subgroup ballot,
  // declare GroupNonUniform + GroupNonUniformBallot capabilities so that
  // OpGroupNonUniformBallot / OpGroupNonUniformBallotBitCount /
  // OpGroupNonUniformBroadcastFirst (used by the listgen ballot path)
  // pass SPIR-V validation. Cheap: 4 SPIR-V words, declared even if the
  // listgen-ballot CompileConfig flag is off (existing
  // OpGroupNonUniformElect / OpGroupNonUniformBroadcast paths also need
  // GroupNonUniform; declaring it here is forward-compatible).
  if (caps_->get(cap::spirv_has_subgroup_ballot)) {
    dynamic_capabilities_.insert(spv::CapabilityGroupNonUniform);
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityGroupNonUniform)
        .commit(&header_);
    ib_.begin(spv::OpCapability)
        .add(spv::CapabilityGroupNonUniformBallot)
        .commit(&header_);
  }

  capability_end_ = header_.size();

  ib_.begin(spv::OpExtension)
      .add("SPV_KHR_storage_buffer_storage_class")
      .commit(&header_);

  if (caps_->get(cap::spirv_has_no_integer_wrap_decoration)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_no_integer_wrap_decoration")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_non_semantic_info)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_non_semantic_info")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_variable_ptr)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_variable_pointers")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_int8_storage)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_8bit_storage")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_int16_storage)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_16bit_storage")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float_add) ||
      caps_->get(cap::spirv_has_atomic_float64_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float64_add)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_EXT_shader_atomic_float_add")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float16_add) ||
      caps_->get(cap::spirv_has_shared_atomic_float16_add)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_EXT_shader_atomic_float16_add")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_atomic_float16_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float16_minmax) ||
      caps_->get(cap::spirv_has_atomic_float_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float_minmax) ||
      caps_->get(cap::spirv_has_atomic_float64_minmax) ||
      caps_->get(cap::spirv_has_shared_atomic_float64_minmax)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_EXT_shader_atomic_float_min_max")
        .commit(&header_);
  }

  if (caps_->get(cap::spirv_has_physical_storage_buffer)) {
    ib_.begin(spv::OpExtension)
        .add("SPV_KHR_physical_storage_buffer")
        .commit(&header_);

    // memory model
    ib_.begin(spv::OpMemoryModel)
        .add_seq(spv::AddressingModelPhysicalStorageBuffer64,
                 spv::MemoryModelGLSL450)
        .commit(&entry_);
  } else {
    ib_.begin(spv::OpMemoryModel)
        .add_seq(spv::AddressingModelLogical, spv::MemoryModelGLSL450)
        .commit(&entry_);
  }

  extension_end_ = header_.size();

  this->init_pre_defs();
}

Value IRBuilder::subgroup_elect() {
  TI_ERROR_IF(!caps_->get(cap::spirv_has_subgroup_basic),
              "Subgroup election requires subgroup basic operations");
  declare_capability(spv::CapabilityGroupNonUniform);
  return make_value(spv::OpGroupNonUniformElect, bool_type(),
                    uint_immediate_number(u32_type(), spv::ScopeSubgroup));
}

Value IRBuilder::subgroup_arithmetic(spv::Op op,
                                     spv::GroupOperation group,
                                     Value value) {
  TI_ERROR_IF(!caps_->get(cap::spirv_has_subgroup_arithmetic),
              "Subgroup arithmetic requires subgroup arithmetic support");
  declare_capability(spv::CapabilityGroupNonUniformArithmetic);
  return make_value(op, value.stype,
                    uint_immediate_number(u32_type(), spv::ScopeSubgroup),
                    group, value);
}

bool IRBuilder::use_cas32_add_zero(const Value &addr) const {
  return cas32_add_zero_ && arch_ == Arch::vulkan &&
         addr.stype.storage_class == spv::StorageClassStorageBuffer &&
         addr.stype.element_type_id == t_uint32_.id;
}

Value IRBuilder::read_cas32_by_add(const Value &addr) {
  // Only for an existing read/write CAS destination. This is an RMW and
  // cannot replace ordinary atomic loads from read-only resources.
  return make_value(spv::OpAtomicIAdd, t_uint32_, addr, const_i32_one_,
                    const_i32_zero_, uint_immediate_number(t_uint32_, 0));
}

void IRBuilder::subgroup_atomic_float_minmax(AtomicOpType op,
                                             Value addr,
                                             Value data) {
  // FMin/FMax have a unique, bit-exact winner among finite normal inputs.
  // An infinity sentinel forces the whole subgroup onto the per-lane path
  // if any input is a signed zero, denormal, infinity or NaN.
  const bool minimum = op == AtomicOpType::min;
  TI_ASSERT(minimum || op == AtomicOpType::max);
  const auto u32 = u32_type();
  const auto zero = uint_immediate_number(u32, 0);
  const auto one = uint_immediate_number(u32, 1);
  const auto invalid =
      uint_immediate_number(u32, minimum ? 0xff800000u : 0x7f800000u);
  const auto normal = [&](Value bits) {
    auto magnitude = make_value(spv::OpBitwiseAnd, u32, bits,
                                uint_immediate_number(u32, 0x7fffffffu));
    return logical_and(ge(magnitude, uint_immediate_number(u32, 0x00800000u)),
                       le(magnitude, uint_immediate_number(u32, 0x7f7fffffu)));
  };
  auto bits = make_value(spv::OpBitcast, u32, data);
  auto input = select(normal(bits), bits, invalid);
  auto winner = subgroup_arithmetic(
      minimum ? spv::OpGroupNonUniformFMin : spv::OpGroupNonUniformFMax,
      spv::GroupOperationReduce, make_value(spv::OpBitcast, data.stype, input));
  auto candidate = make_value(spv::OpBitcast, u32, winner);

  auto attempt = new_label();
  auto join = new_label();
  auto entry = current_label();
  auto leader = logical_and(subgroup_elect(), ne(candidate, invalid));
  make_inst(spv::OpSelectionMerge, join, spv::SelectionControlMaskNone);
  make_inst(spv::OpBranchConditional, leader, attempt, join);
  start_label(attempt);
  auto old = use_cas32_add_zero(addr)
                 ? read_cas32_by_add(addr)
                 : make_value(spv::OpAtomicLoad, u32, addr, const_i32_one_,
                              const_i32_zero_);
  auto valid = normal(old);
  auto value = make_value(spv::OpBitcast, data.stype, old);
  auto better = minimum ? lt(winner, value) : gt(winner, value);
  // A dominated update completes at the atomic load. Only a possible
  // improvement of a normal destination needs to contend on the CAS.
  auto update = new_label();
  auto resolved = new_label();
  auto needs_update = logical_and(valid, better);
  auto unchanged = select(valid, one, zero);
  make_inst(spv::OpSelectionMerge, resolved, spv::SelectionControlMaskNone);
  make_inst(spv::OpBranchConditional, needs_update, update, resolved);
  start_label(update);
  auto seen =
      make_value(spv::OpAtomicCompareExchange, u32, addr, const_i32_one_,
                 const_i32_zero_, const_i32_zero_, candidate, old);
  auto success = select(eq(seen, old), one, zero);
  make_inst(spv::OpBranch, resolved);
  start_label(resolved);
  auto result = make_phi(u32, 2);
  result.set_incoming(0, unchanged, attempt);
  result.set_incoming(1, success, update);
  make_inst(spv::OpBranch, join);
  start_label(join);
  auto vote = make_phi(u32, 2);
  vote.set_incoming(0, zero, entry);
  vote.set_incoming(1, result, resolved);
  auto committed = subgroup_arithmetic(spv::OpGroupNonUniformUMax,
                                       spv::GroupOperationReduce, vote);
  auto fallback = new_label();
  auto done = new_label();
  auto retry = eq(committed, zero);
  make_inst(spv::OpSelectionMerge, done, spv::SelectionControlMaskNone);
  make_inst(spv::OpBranchConditional, retry, fallback, done);
  start_label(fallback);
  float_atomic(op, addr, data, PrimitiveType::f32);
  make_inst(spv::OpBranch, done);
  start_label(done);
}

Value IRBuilder::subgroup_shuffle(spv::Op op, Value value, Value index) {
  const bool relative = op == spv::OpGroupNonUniformShuffleUp ||
                        op == spv::OpGroupNonUniformShuffleDown;
  TI_ASSERT(relative || op == spv::OpGroupNonUniformShuffle ||
            op == spv::OpGroupNonUniformShuffleXor);
  const auto capability = relative
                              ? DeviceCapability::spirv_has_subgroup_shuffle_relative
                              : DeviceCapability::spirv_has_subgroup_shuffle;
  TI_ERROR_IF(!caps_->get(capability),
              "Subgroup shuffle requires device capability '{}'",
              to_string(capability));
  declare_capability(spv::CapabilityGroupNonUniform);
  declare_capability(relative ? spv::CapabilityGroupNonUniformShuffleRelative
                              : spv::CapabilityGroupNonUniformShuffle);
  return make_value(op, value.stype,
                    int_immediate_number(u32_type(), spv::ScopeSubgroup),
                    value, index);
}

void IRBuilder::declare_capability(spv::Capability capability) {
  if (!dynamic_capabilities_.insert(capability).second) {
    return;
  }
  std::vector<std::uint32_t> instruction;
  ib_.begin(spv::OpCapability).add(capability).commit(&instruction);
  header_.insert(header_.begin() + capability_end_, instruction.begin(),
                 instruction.end());
  capability_end_ += instruction.size();
  extension_end_ += instruction.size();
}

void IRBuilder::declare_extension(const std::string &extension) {
  if (!dynamic_extensions_.insert(extension).second) {
    return;
  }
  std::vector<std::uint32_t> instruction;
  ib_.begin(spv::OpExtension).add(extension).commit(&instruction);
  header_.insert(header_.begin() + extension_end_, instruction.begin(),
                 instruction.end());
  extension_end_ += instruction.size();
}

std::vector<uint32_t> IRBuilder::finalize() {
  std::vector<uint32_t> data;
  // set bound
  const int bound_loc = 3;
  header_[bound_loc] = id_counter_;
  data.insert(data.end(), header_.begin(), header_.end());
  data.insert(data.end(), entry_.begin(), entry_.end());
  data.insert(data.end(), exec_mode_.begin(), exec_mode_.end());
  data.insert(data.end(), strings_.begin(), strings_.end());
  data.insert(data.end(), names_.begin(), names_.end());
  data.insert(data.end(), decorate_.begin(), decorate_.end());
  data.insert(data.end(), global_.begin(), global_.end());
  data.insert(data.end(), completed_functions_.begin(),
              completed_functions_.end());
  data.insert(data.end(), func_header_.begin(), func_header_.end());
  data.insert(data.end(), func_prologue_.begin(), func_prologue_.end());
  data.insert(data.end(), function_.begin(), function_.end());
  return data;
}

Value IRBuilder::new_function(const SType &result,
                              const std::vector<SType> &parameters) {
  std::vector<uint32_t> key{result.id};
  for (const auto &parameter : parameters)
    key.push_back(parameter.id);
  auto found = function_type_tbl_.find(key);
  if (found == function_type_tbl_.end()) {
    SType type;
    type.id = id_counter_++;
    type.flag = TypeKind::kFunc;
    declare_global(spv::OpTypeFunction, type, key);
    found = function_type_tbl_.emplace(key, type).first;
  }
  return new_value(found->second, ValueKind::kFunction);
}

std::vector<Value> IRBuilder::start_function(
    const Value &func,
    const SType &result,
    const std::vector<SType> &parameters,
    bool inline_hint) {
  completed_functions_.insert(completed_functions_.end(), func_header_.begin(),
                              func_header_.end());
  completed_functions_.insert(completed_functions_.end(), func_prologue_.begin(),
                              func_prologue_.end());
  completed_functions_.insert(completed_functions_.end(), function_.begin(),
                              function_.end());
  func_header_.clear();
  func_prologue_.clear();
  grid_extents_.clear();
  function_.clear();
  value_name_tbl_.clear();
  ib_.begin(spv::OpFunction)
      .add_seq(result, func,
               inline_hint ? spv::FunctionControlInlineMask
                           : spv::FunctionControlMaskNone,
               func.stype)
      .commit(&func_header_);
  std::vector<Value> values;
  for (const auto &type : parameters) {
    auto value = new_value(type, ValueKind::kNormal);
    ib_.begin(spv::OpFunctionParameter)
        .add_seq(type, value)
        .commit(&func_header_);
    values.push_back(value);
  }
  auto label = new_label();
  ib_.begin(spv::OpLabel).add_seq(label).commit(&func_header_);
  curr_label_ = label;
  return values;
}

SType IRBuilder::value_type(const DataType &dt) {
  if (dt->is<PrimitiveType>())
    return get_primitive_type(dt);
  const auto key = static_cast<const Type *>(dt);
  if (auto found = value_type_tbl_.find(key); found != value_type_tbl_.end())
    return found->second;
  std::vector<SType> members;
  if (auto type = dt->cast<lang::StructType>()) {
    for (const auto &element : type->elements())
      members.push_back(value_type(element.type));
  } else if (auto type = dt->cast<TensorType>()) {
    members.assign(type->get_num_elements(),
                   value_type(type->get_element_type()));
  } else {
    TI_ERROR("Unsupported SPIR-V function value type: {}", dt->to_string());
  }
  SType type;
  type.id = id_counter_++;
  type.dt = dt;
  type.flag = TypeKind::kStruct;
  declare_global(spv::OpTypeStruct, type, members);
  value_type_tbl_[key] = type;
  return type;
}

void IRBuilder::init_pre_defs() {
  ext_glsl450_ = ext_inst_import("GLSL.std.450");
  if (caps_->get(cap::spirv_has_non_semantic_info)) {
    debug_printf_ = ext_inst_import("NonSemantic.DebugPrintf");
  }

  t_bool_ = declare_primitive_type(get_data_type<bool>());
  if (caps_->get(cap::spirv_has_int8)) {
    t_int8_ = declare_primitive_type(get_data_type<int8>());
    t_uint8_ = declare_primitive_type(get_data_type<uint8>());
  }
  if (caps_->get(cap::spirv_has_int16)) {
    t_int16_ = declare_primitive_type(get_data_type<int16>());
    t_uint16_ = declare_primitive_type(get_data_type<uint16>());
  }
  t_int32_ = declare_primitive_type(get_data_type<int32>());
  t_uint32_ = declare_primitive_type(get_data_type<uint32>());
  if (caps_->get(cap::spirv_has_int64)) {
    t_int64_ = declare_primitive_type(get_data_type<int64>());
    t_uint64_ = declare_primitive_type(get_data_type<uint64>());
  }
  t_fp32_ = declare_primitive_type(get_data_type<float32>());
  if (caps_->get(cap::spirv_has_float16)) {
    t_fp16_ = declare_primitive_type(PrimitiveType::f16);
  }
  if (caps_->get(cap::spirv_has_float64)) {
    t_fp64_ = declare_primitive_type(get_data_type<float64>());
  }
  // declare void, and void functions
  t_void_.id = id_counter_++;
  ib_.begin(spv::OpTypeVoid).add(t_void_).commit(&global_);
  t_void_func_.id = id_counter_++;
  ib_.begin(spv::OpTypeFunction)
      .add_seq(t_void_func_, t_void_)
      .commit(&global_);
  function_type_tbl_[{t_void_.id}] = t_void_func_;

  // compute shader related types
  t_v2_int_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v2_int_)
      .add_seq(t_int32_, 2)
      .commit(&global_);

  t_v3_int_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v3_int_)
      .add_seq(t_int32_, 3)
      .commit(&global_);

  t_v3_uint_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v3_uint_)
      .add_seq(t_uint32_, 3)
      .commit(&global_);

  // §16.12 (S2, 2026-05-05): uvec4 result type for OpGroupNonUniformBallot.
  // Gated on device cap to avoid changing SPIR-V output on devices that
  // do not support subgroup ballot. Used iff
  // CompileConfig::spirv_listgen_subgroup_ballot is on at codegen time.
  if (caps_->get(cap::spirv_has_subgroup_ballot)) {
    t_v4_uint_.id = id_counter_++;
    ib_.begin(spv::OpTypeVector)
        .add(t_v4_uint_)
        .add_seq(t_uint32_, 4)
        .commit(&global_);
  }

  t_v4_fp32_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v4_fp32_)
      .add_seq(t_fp32_, 4)
      .commit(&global_);

  t_v2_fp32_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v2_fp32_)
      .add_seq(t_fp32_, 2)
      .commit(&global_);

  t_v3_fp32_.id = id_counter_++;
  ib_.begin(spv::OpTypeVector)
      .add(t_v3_fp32_)
      .add_seq(t_fp32_, 3)
      .commit(&global_);

  // pre-defined constants
  const_i32_zero_ = int_immediate_number(t_int32_, 0);
  const_i32_one_ = int_immediate_number(t_int32_, 1);
}

Value IRBuilder::debug_string(std::string s) {
  Value val = new_value(SType(), ValueKind::kNormal);
  ib_.begin(spv::OpString).add_seq(val, s).commit(&strings_);
  return val;
}

PhiValue IRBuilder::make_phi(const SType &out_type, uint32_t num_incoming) {
  Value val = new_value(out_type, ValueKind::kNormal);
  ib_.begin(spv::OpPhi).add_seq(out_type, val);
  for (uint32_t i = 0; i < 2 * num_incoming; ++i) {
    ib_.add(0);
  }

  PhiValue phi;
  phi.id = val.id;
  phi.stype = out_type;
  phi.flag = ValueKind::kNormal;
  phi.instr = ib_.commit(&function_);
  return phi;
}

Value IRBuilder::int_immediate_number(const SType &dtype,
                                      int64_t value,
                                      bool cache) {
  TI_ASSERT(is_integral(dtype.dt));
  return get_const(dtype, reinterpret_cast<uint64_t *>(&value), cache);
}

Value IRBuilder::uint_immediate_number(const SType &dtype,
                                       uint64_t value,
                                       bool cache) {
  TI_ASSERT(is_integral(dtype.dt));
  return get_const(dtype, &value, cache);
}

Value IRBuilder::float_immediate_number(const SType &dtype,
                                        double value,
                                        bool cache) {
  TI_ASSERT(is_real(dtype.dt));
  if (data_type_bits(dtype.dt) == 64) {
    return get_const(dtype, reinterpret_cast<uint64_t *>(&value), cache);
  } else if (data_type_bits(dtype.dt) == 32) {
    float fvalue = static_cast<float>(value);
    uint32_t *ptr = reinterpret_cast<uint32_t *>(&fvalue);
    uint64_t data = ptr[0];
    return get_const(dtype, &data, cache);
  } else if (data_type_bits(dtype.dt) == 16) {
    float fvalue = static_cast<float>(value);
    uint64_t data = fp16_ieee_from_fp32_value(fvalue);
    return get_const(dtype, &data, cache);
  } else {
    TI_ERROR("Type {} not supported.", dtype.dt->to_string());
  }
}

SType IRBuilder::get_null_type() {
  SType res;
  res.id = id_counter_++;
  return res;
}

SType IRBuilder::get_primitive_type(const DataType &dt) const {
  if (dt->is_primitive(PrimitiveTypeID::u1)) {
    return t_bool_;
  } else if (dt->is_primitive(PrimitiveTypeID::f16)) {
    if (!caps_->get(cap::spirv_has_float16))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_fp16_;
  } else if (dt->is_primitive(PrimitiveTypeID::f32)) {
    return t_fp32_;
  } else if (dt->is_primitive(PrimitiveTypeID::f64)) {
    if (!caps_->get(cap::spirv_has_float64))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_fp64_;
  } else if (dt->is_primitive(PrimitiveTypeID::i8)) {
    if (!caps_->get(cap::spirv_has_int8))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_int8_;
  } else if (dt->is_primitive(PrimitiveTypeID::i16)) {
    if (!caps_->get(cap::spirv_has_int16))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_int16_;
  } else if (dt->is_primitive(PrimitiveTypeID::i32)) {
    return t_int32_;
  } else if (dt->is_primitive(PrimitiveTypeID::i64)) {
    if (!caps_->get(cap::spirv_has_int64))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_int64_;
  } else if (dt->is_primitive(PrimitiveTypeID::u8)) {
    if (!caps_->get(cap::spirv_has_int8))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_uint8_;
  } else if (dt->is_primitive(PrimitiveTypeID::u16)) {
    if (!caps_->get(cap::spirv_has_int16))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_uint16_;
  } else if (dt->is_primitive(PrimitiveTypeID::u32)) {
    return t_uint32_;
  } else if (dt->is_primitive(PrimitiveTypeID::u64)) {
    if (!caps_->get(cap::spirv_has_int64))
      TI_ERROR("Type {} not supported.", dt->to_string());
    return t_uint64_;
  } else {
    TI_ERROR("Type {} not supported.", dt->to_string());
  }
}

SType IRBuilder::from_taichi_type(const DataType &dt, bool has_buffer_ptr) {
  if (dt->is<PrimitiveType>()) {
    return get_primitive_type(dt);
  } else if (dt->is<PointerType>()) {
    if (has_buffer_ptr) {
      return t_uint64_;
    } else {
      return t_uint32_;
    }
  } else if (auto struct_type = dt->cast<lang::StructType>()) {
    const auto key =
        std::make_pair(static_cast<const Type *>(dt), has_buffer_ptr);
    if (const auto found = taichi_struct_type_tbl_.find(key);
        found != taichi_struct_type_tbl_.end()) {
      return found->second;
    }
    std::vector<std::tuple<SType, std::string, size_t>> components;
    for (const auto &[type, name, offset] : struct_type->elements()) {
      components.push_back(std::make_tuple(
          from_taichi_type(type, has_buffer_ptr), name, offset));
    }
    const auto result = create_struct_type(components);
    taichi_struct_type_tbl_[key] = result;
    return result;
  } else {
    TI_ERROR("Type {} not supported.", dt->to_string());
  }
}

size_t IRBuilder::get_primitive_type_size(const DataType &dt) const {
  if (!dt->is<PrimitiveType>()) {
    TI_ERROR("Type {} not supported.", dt->to_string());
  }
  if (dt == PrimitiveType::i64 || dt == PrimitiveType::u64 ||
      dt == PrimitiveType::f64) {
    return 8;
  } else if (dt == PrimitiveType::i32 || dt == PrimitiveType::u32 ||
             dt == PrimitiveType::f32) {
    return 4;
  } else if (dt == PrimitiveType::i16 || dt == PrimitiveType::u16 ||
             dt == PrimitiveType::f16) {
    return 2;
  } else {
    return 1;
  }
}

SType IRBuilder::get_primitive_uint_type(const DataType &dt) const {
  if (dt == PrimitiveType::i64 || dt == PrimitiveType::u64 ||
      dt == PrimitiveType::f64) {
    return t_uint64_;
  } else if (dt == PrimitiveType::i32 || dt == PrimitiveType::u32 ||
             dt == PrimitiveType::f32) {
    return t_uint32_;
  } else if (dt == PrimitiveType::i16 || dt == PrimitiveType::u16 ||
             dt == PrimitiveType::f16) {
    return t_uint16_;
  } else if (dt == PrimitiveType::u1) {
    return t_bool_;
  } else {
    return t_uint8_;
  }
}

DataType IRBuilder::get_taichi_uint_type(const DataType &dt) const {
  if (dt == PrimitiveType::i64 || dt == PrimitiveType::u64 ||
      dt == PrimitiveType::f64) {
    return PrimitiveType::u64;
  } else if (dt == PrimitiveType::i32 || dt == PrimitiveType::u32 ||
             dt == PrimitiveType::f32) {
    return PrimitiveType::u32;
  } else if (dt == PrimitiveType::i16 || dt == PrimitiveType::u16 ||
             dt == PrimitiveType::f16) {
    return PrimitiveType::u16;
  } else if (dt == PrimitiveType::u1) {
    return PrimitiveType::u1;
  } else {
    return PrimitiveType::u8;
  }
}

SType IRBuilder::get_pointer_type(const SType &value_type,
                                  spv::StorageClass storage_class) {
  auto key = std::make_pair(value_type.id, storage_class);
  auto it = pointer_type_tbl_.find(key);
  if (it != pointer_type_tbl_.end()) {
    return it->second;
  }
  SType t;
  t.id = id_counter_++;
  t.flag = TypeKind::kPtr;
  t.element_type_id = value_type.id;
  t.storage_class = storage_class;
  ib_.begin(spv::OpTypePointer)
      .add_seq(t, storage_class, value_type)
      .commit(&global_);
  pointer_type_tbl_[key] = t;
  return t;
}

SType IRBuilder::get_underlying_image_type(const SType &primitive_type,
                                           int num_dimensions, bool depth) {
  // Dimensions are positive; negative keys distinguish depth sampled types.
  auto key = std::make_pair(primitive_type.id, depth ? -num_dimensions : num_dimensions);

  auto it = sampled_image_underlying_image_type_.find(key);
  if (it != sampled_image_underlying_image_type_.end()) {
    return it->second;
  }

  int img_id = id_counter_++;
  spv::Dim dim;
  if (num_dimensions == 1) {
    declare_capability(spv::CapabilitySampled1D);
    dim = spv::Dim1D;
  } else if (num_dimensions == 2) {
    dim = spv::Dim2D;
  } else if (num_dimensions == 3) {
    dim = spv::Dim3D;
  } else {
    TI_ERROR("Unsupported number of dimensions: {}", num_dimensions);
  }
  ib_.begin(spv::OpTypeImage)
      .add_seq(img_id, primitive_type, dim,
               /*Depth=*/depth ? 1 : 0, /*Arrayed=*/0, /*MS=*/0, /*Sampled=*/1,
               spv::ImageFormatUnknown)
      .commit(&global_);

  SType image_type;
  image_type.id = img_id;
  image_type.flag = TypeKind::kImage;
  sampled_image_underlying_image_type_[key] = image_type;

  return image_type;
}

SType IRBuilder::get_sampled_image_type(const SType &primitive_type,
                                        int num_dimensions, bool depth) {
  auto key = std::make_pair(primitive_type.id, depth ? -num_dimensions : num_dimensions);
  auto it = sampled_image_ptr_tbl_.find(key);
  if (it != sampled_image_ptr_tbl_.end()) {
    return it->second;
  }

  SType image_type = get_underlying_image_type(primitive_type, num_dimensions, depth);
  int img_id = image_type.id;

  SType sampled_t;
  sampled_t.id = id_counter_++;
  sampled_t.flag = TypeKind::kImage;
  ib_.begin(spv::OpTypeSampledImage)
      .add_seq(sampled_t, img_id)
      .commit(&global_);
  sampled_image_ptr_tbl_[key] = sampled_t;

  return sampled_t;
}

SType IRBuilder::get_storage_image_type(BufferFormat format,
                                        int num_dimensions) {
  auto key = std::make_pair(format, num_dimensions);
  auto it = storage_image_ptr_tbl_.find(key);
  if (it != storage_image_ptr_tbl_.end()) {
    return it->second;
  }
  int img_id = id_counter_++;

  spv::Dim dim;
  if (num_dimensions == 1) {
    declare_capability(spv::CapabilitySampled1D);
    declare_capability(spv::CapabilityImage1D);
    dim = spv::Dim1D;
  } else if (num_dimensions == 2) {
    dim = spv::Dim2D;
  } else if (num_dimensions == 3) {
    dim = spv::Dim3D;
  } else {
    TI_ERROR("Unsupported number of dimensions: {}", num_dimensions);
  }

  const std::unordered_map<BufferFormat, spv::ImageFormat> format2spv = {
      {BufferFormat::r8, spv::ImageFormatR8},
      {BufferFormat::rg8, spv::ImageFormatRg8},
      {BufferFormat::rgba8, spv::ImageFormatRgba8},
      {BufferFormat::rgba8srgb, spv::ImageFormatRgba8},
      {BufferFormat::r8u, spv::ImageFormatR8ui},
      {BufferFormat::rg8u, spv::ImageFormatRg8ui},
      {BufferFormat::rgba8u, spv::ImageFormatRgba8ui},
      {BufferFormat::r8i, spv::ImageFormatR8i},
      {BufferFormat::rg8i, spv::ImageFormatRg8i},
      {BufferFormat::rgba8i, spv::ImageFormatRgba8i},
      {BufferFormat::r16, spv::ImageFormatR16},
      {BufferFormat::rg16, spv::ImageFormatRg16},
      {BufferFormat::rgba16, spv::ImageFormatRgba16},
      {BufferFormat::r16u, spv::ImageFormatR16ui},
      {BufferFormat::rg16u, spv::ImageFormatRg16ui},
      {BufferFormat::rgba16u, spv::ImageFormatRgba16ui},
      {BufferFormat::r16i, spv::ImageFormatR16i},
      {BufferFormat::rg16i, spv::ImageFormatRg16i},
      {BufferFormat::rgba16i, spv::ImageFormatRgba16i},
      {BufferFormat::r16f, spv::ImageFormatR16f},
      {BufferFormat::rg16f, spv::ImageFormatRg16f},
      {BufferFormat::rgba16f, spv::ImageFormatRgba16f},
      {BufferFormat::r32u, spv::ImageFormatR32ui},
      {BufferFormat::rg32u, spv::ImageFormatRg32ui},
      {BufferFormat::rgba32u, spv::ImageFormatRgba32ui},
      {BufferFormat::r32i, spv::ImageFormatR32i},
      {BufferFormat::rg32i, spv::ImageFormatRg32i},
      {BufferFormat::rgba32i, spv::ImageFormatRgba32i},
      {BufferFormat::r32f, spv::ImageFormatR32f},
      {BufferFormat::rg32f, spv::ImageFormatRg32f},
      {BufferFormat::rgba32f, spv::ImageFormatRgba32f},
      {BufferFormat::depth16, spv::ImageFormatR16},
      {BufferFormat::depth32f, spv::ImageFormatR32f}};

  if (format2spv.find(format) == format2spv.end()) {
    TI_ERROR("Unsupported image format", num_dimensions);
  }
  spv::ImageFormat spv_format = format2spv.at(format);
  if (storage_image_format_requires_extended_capability(format)) {
    TI_ERROR_IF(
        !caps_->get(cap::spirv_has_storage_image_extended_formats),
        "Storage image format {} requires extended-format shader support.",
        static_cast<std::uint32_t>(format));
    declare_capability(spv::CapabilityStorageImageExtendedFormats);
  }

  const SType sampled_type = get_storage_image_sampled_type(format);
  ib_.begin(spv::OpTypeImage)
      .add_seq(img_id, sampled_type, dim,
               /*Depth=*/0, /*Arrayed=*/0, /*MS=*/0, /*Sampled=*/2, spv_format)
      .commit(&global_);
  SType img_t;
  img_t.id = img_id;
  img_t.flag = TypeKind::kImage;
  storage_image_ptr_tbl_[key] = img_t;
  return img_t;
}

SType IRBuilder::get_storage_image_sampled_type(BufferFormat format) const {
  const DataType sampled_type =
      buffer_format2storage_image_sampled_type(format);
  if (sampled_type == PrimitiveType::i32) {
    return t_int32_;
  }
  if (sampled_type == PrimitiveType::u32) {
    return t_uint32_;
  }
  TI_ASSERT(sampled_type == PrimitiveType::f32);
  return t_fp32_;
}

SType IRBuilder::get_storage_image_texel_type(BufferFormat format) {
  const DataType sampled_type =
      buffer_format2storage_image_sampled_type(format);
  if (sampled_type == PrimitiveType::i32) {
    if (t_v4_int_.id == 0) {
      t_v4_int_.id = id_counter_++;
      ib_.begin(spv::OpTypeVector)
          .add(t_v4_int_)
          .add_seq(t_int32_, 4)
          .commit(&global_);
    }
    return t_v4_int_;
  }
  if (sampled_type == PrimitiveType::u32) {
    if (t_v4_uint_.id == 0) {
      t_v4_uint_.id = id_counter_++;
      ib_.begin(spv::OpTypeVector)
          .add(t_v4_uint_)
          .add_seq(t_uint32_, 4)
          .commit(&global_);
    }
    return t_v4_uint_;
  }
  TI_ASSERT(sampled_type == PrimitiveType::f32);
  return t_v4_fp32_;
}

SType IRBuilder::get_storage_pointer_type(const SType &value_type) {
  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  return get_pointer_type(value_type, storage_class);
}

SType IRBuilder::get_array_type(const SType &_value_type,
                                uint32_t num_elems,
                                bool has_buffer_layout) {
  auto value_type = _value_type;
  // Only interface buffers need a physical integer representation for bool.
  // Function arrays (including AD branch histories) and their access chains
  // must agree on the logical element type.
  if (has_buffer_layout && value_type.dt->is_primitive(PrimitiveTypeID::u1)) {
    value_type = i32_type();
  }
  SType arr_type;
  arr_type.id = id_counter_++;
  arr_type.flag = TypeKind::kPtr;
  arr_type.element_type_id = value_type.id;

  if (num_elems != 0) {
    Value length = uint_immediate_number(t_uint32_, num_elems);
    ib_.begin(spv::OpTypeArray)
        .add_seq(arr_type, value_type, length)
        .commit(&global_);
  } else {
    ib_.begin(spv::OpTypeRuntimeArray)
        .add_seq(arr_type, value_type)
        .commit(&global_);
  }

  if (!has_buffer_layout) {
    return arr_type;
  }

  uint32_t nbytes;
  if (value_type.flag == TypeKind::kPrimitive) {
    const auto nbits = data_type_bits(value_type.dt);
    nbytes = static_cast<uint32_t>(nbits) / 8;
  } else if (value_type.flag == TypeKind::kSNodeStruct) {
    nbytes = value_type.snode_desc.container_stride;
  } else {
    TI_ERROR("buffer type must be primitive or snode struct");
  }

  if (nbytes == 0) {
    if (value_type.flag == TypeKind::kPrimitive) {
      TI_WARN("Invalid primitive bit size");
    } else {
      TI_WARN("Invalid container stride");
    }
  }

  // decorate the array type
  this->decorate(spv::OpDecorate, arr_type, spv::DecorationArrayStride, nbytes);

  return arr_type;
}

SType IRBuilder::get_struct_array_type(const SType &value_type,
                                       uint32_t num_elems) {
  SType arr_type = get_array_type(value_type, num_elems, true);

  // declare struct of array
  SType struct_type;
  struct_type.id = id_counter_++;
  struct_type.flag = TypeKind::kStruct;
  struct_type.element_type_id = value_type.id;
  ib_.begin(spv::OpTypeStruct).add_seq(struct_type, arr_type).commit(&global_);
  // decorate the array type.
  ib_.begin(spv::OpMemberDecorate)
      .add_seq(struct_type, 0, spv::DecorationOffset, 0)
      .commit(&decorate_);

  if (caps_->get(cap::spirv_version) < 0x10300) {
    // NOTE: BufferBlock was deprecated in SPIRV 1.3
    // use StorageClassStorageBuffer instead.
    // runtime array are always decorated as BufferBlock(shader storage buffer)
    if (num_elems == 0) {
      this->decorate(spv::OpDecorate, struct_type, spv::DecorationBufferBlock);
    }
  } else {
    this->decorate(spv::OpDecorate, struct_type, spv::DecorationBlock);
  }

  return struct_type;
}

Value IRBuilder::zero_record(const std::vector<SType> &members) {
  TI_ASSERT(!members.empty());
  SType type;
  type.id = id_counter_++;
  type.flag = TypeKind::kStruct;
  auto &record = ib_.begin(spv::OpTypeStruct).add_seq(type);
  for (const auto &member : members)
    record.add_seq(member);
  record.commit(&global_);
  auto value = new_value(type, ValueKind::kConstant);
  ib_.begin(spv::OpConstantNull).add_seq(type, value).commit(&global_);
  return value;
}

SType IRBuilder::create_struct_type(
    std::vector<std::tuple<SType, std::string, size_t>> &components) {
  SType struct_type;
  struct_type.id = id_counter_++;
  struct_type.flag = TypeKind::kStruct;

  auto &builder = ib_.begin(spv::OpTypeStruct).add_seq(struct_type);

  for (auto &[type, name, offset] : components) {
    builder.add_seq(type);
  }

  builder.commit(&global_);

  int i = 0;
  for (auto &[type, name, offset] : components) {
    this->decorate(spv::OpMemberDecorate, struct_type, i, spv::DecorationOffset,
                   offset);
    this->debug_name(spv::OpMemberName, struct_type, i, name);
    i++;
  }

  return struct_type;
}

Value IRBuilder::buffer_struct_argument(const SType &struct_type,
                                        uint32_t descriptor_set,
                                        uint32_t binding,
                                        const std::string &name) {
  // NOTE: BufferBlock was deprecated in SPIRV 1.3
  // use StorageClassStorageBuffer instead.
  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  this->debug_name(spv::OpName, struct_type, name + "_t");

  if (caps_->get(cap::spirv_version) < 0x10300) {
    // NOTE: BufferBlock was deprecated in SPIRV 1.3
    // use StorageClassStorageBuffer instead.
    // runtime array are always decorated as BufferBlock(shader storage buffer)
    this->decorate(spv::OpDecorate, struct_type, spv::DecorationBufferBlock);
  } else {
    this->decorate(spv::OpDecorate, struct_type, spv::DecorationBlock);
  }

  SType ptr_type = get_pointer_type(struct_type, storage_class);

  this->debug_name(spv::OpName, ptr_type, name + "_ptr");

  Value val = new_value(ptr_type, ValueKind::kStructArrayPtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, val, storage_class)
      .commit(&global_);

  this->debug_name(spv::OpName, val, name);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);
  return val;
}

Value IRBuilder::uniform_struct_argument(const SType &struct_type,
                                         uint32_t descriptor_set,
                                         uint32_t binding,
                                         const std::string &name) {
  // NOTE: BufferBlock was deprecated in SPIRV 1.3
  // use StorageClassStorageBuffer instead.
  spv::StorageClass storage_class = spv::StorageClassUniform;

  this->debug_name(spv::OpName, struct_type, name + "_t");

  this->decorate(spv::OpDecorate, struct_type, spv::DecorationBlock);

  SType ptr_type = get_pointer_type(struct_type, storage_class);

  this->debug_name(spv::OpName, ptr_type, name + "_ptr");

  Value val = new_value(ptr_type, ValueKind::kStructArrayPtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, val, storage_class)
      .commit(&global_);

  this->debug_name(spv::OpName, val, name);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);
  return val;
}

Value IRBuilder::buffer_argument(const SType &value_type,
                                 uint32_t descriptor_set,
                                 uint32_t binding,
                                 const std::string &name) {
  // NOTE: BufferBlock was deprecated in SPIRV 1.3
  // use StorageClassStorageBuffer instead.
  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  SType sarr_type = get_struct_array_type(value_type, 0);

  auto typed_name = name + "_" + value_type.dt.to_string();

  this->debug_name(spv::OpName, sarr_type, typed_name + "_struct_array");

  SType ptr_type = get_pointer_type(sarr_type, storage_class);

  this->debug_name(spv::OpName, sarr_type, typed_name + "_ptr");

  Value val = new_value(ptr_type, ValueKind::kStructArrayPtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, val, storage_class)
      .commit(&global_);

  this->debug_name(spv::OpName, val, typed_name);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);
  return val;
}

Value IRBuilder::grid_buffer_length(Value root) {
  TI_ASSERT(root.flag == ValueKind::kStructArrayPtr);
  // Only the trailer is immutable. Emit its loads in the function entry
  // block so that they dominate every loop, continuation and branch.
  auto &length = grid_extents_[{root.id, 0}];
  if (!length.id) {
    length = new_value(t_uint32_, ValueKind::kNormal);
    ib_.begin(spv::OpArrayLength)
        .add_seq(t_uint32_, length, root, 0u)
        .commit(&func_prologue_);
  }
  return length;
}

Value IRBuilder::grid_layout_word(Value root, uint32_t from_end) {
  TI_ASSERT(from_end > 0);
  auto length = grid_buffer_length(root);
  auto &extent = grid_extents_[{root.id, from_end}];
  if (!extent.id) {
    auto distance = uint_immediate_number(t_uint32_, from_end);
    auto index = new_value(t_uint32_, ValueKind::kNormal);
    ib_.begin(spv::OpISub)
        .add_seq(t_uint32_, index, length, distance)
        .commit(&func_prologue_);
    auto type = get_pointer_type(t_uint32_, root.stype.storage_class);
    auto ptr = new_value(type, ValueKind::kVariablePtr);
    ib_.begin(spv::OpAccessChain)
        .add_seq(type, ptr, root, const_i32_zero_, index)
        .commit(&func_prologue_);
    extent = new_value(t_uint32_, ValueKind::kNormal);
    ib_.begin(spv::OpLoad)
        .add_seq(t_uint32_, extent, ptr)
        .commit(&func_prologue_);
  }
  return extent;
}

Value IRBuilder::struct_array_access(const SType &res_type,
                                     Value buffer,
                                     Value index,
                                     Instr *access_chain) {
  // C-2.5 (2026-05): if the buffer is a chunked descriptor array, this
  // call has historically been used for meta-zone access (freelist head,
  // freelist links, watermark) which all live at fixed offsets in
  // chunk[0]. Auto-route to chunk[0] so existing meta callers stay
  // byte-equivalent without per-site changes; cell-data callers must use
  // struct_array_access_chunked explicitly with the runtime chunk_idx.
  if (buffer.flag == ValueKind::kChunkedArrayPtr) {
    Value zero_chunk = uint_immediate_number(t_uint32_, 0);
    return struct_array_access_chunked(res_type, buffer, zero_chunk, index);
  }
  TI_ASSERT(buffer.flag == ValueKind::kStructArrayPtr);
  TI_ASSERT(res_type.flag == TypeKind::kPrimitive);

  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  SType ptr_type = this->get_pointer_type(res_type, storage_class);
  Value ret = new_value(ptr_type, ValueKind::kVariablePtr);
  auto instr = ib_.begin(spv::OpAccessChain)
                   .add_seq(ptr_type, ret, buffer, const_i32_zero_, index)
                   .commit(&function_);
  if (access_chain)
    *access_chain = instr;

  return ret;
}

Value IRBuilder::buffer_array_argument(const SType &value_type,
                                       uint32_t descriptor_set,
                                       uint32_t binding,
                                       uint32_t array_count,
                                       const std::string &name) {
  // C-2.5 (2026-05): descriptor array of storage buffers. Layout:
  //   %ssbo_struct = OpTypeStruct { OpTypeRuntimeArray value_type } + Block
  //   %arr         = OpTypeArray %ssbo_struct array_count
  //   %arr_ptr     = OpTypePointer StorageBuffer %arr
  //   %var         = OpVariable %arr_ptr StorageBuffer
  //   OpDecorate %var DescriptorSet ds Binding b
  // Vulkan side uses a single binding with descriptorCount=array_count
  // and N VkDescriptorBufferInfo entries; SPIR-V side accesses chunk[k]
  // via OpAccessChain on the array variable.
  TI_ASSERT(array_count > 0);
  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  SType sarr_type = get_struct_array_type(value_type, 0);

  auto typed_name = name + "_" + value_type.dt.to_string();
  this->debug_name(spv::OpName, sarr_type, typed_name + "_struct_array");

  // Outer fixed-size array of SSBO structs (descriptor array).
  SType outer_arr_type;
  outer_arr_type.id = id_counter_++;
  outer_arr_type.flag = TypeKind::kPtr;
  outer_arr_type.element_type_id = sarr_type.id;
  Value count_const = uint_immediate_number(t_uint32_, array_count);
  ib_.begin(spv::OpTypeArray)
      .add_seq(outer_arr_type, sarr_type, count_const)
      .commit(&global_);
  this->debug_name(spv::OpName, outer_arr_type,
                   typed_name + "_chunked_array");

  SType ptr_type = get_pointer_type(outer_arr_type, storage_class);
  this->debug_name(spv::OpName, ptr_type, typed_name + "_chunked_ptr");

  Value val = new_value(ptr_type, ValueKind::kChunkedArrayPtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, val, storage_class)
      .commit(&global_);
  this->debug_name(spv::OpName, val, typed_name);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);
  return val;
}

Value IRBuilder::struct_array_access_chunked(const SType &res_type,
                                             Value chunked_buffer,
                                             Value chunk_idx,
                                             Value slot_word_idx) {
  TI_ASSERT(chunked_buffer.flag == ValueKind::kChunkedArrayPtr);
  TI_ASSERT(res_type.flag == TypeKind::kPrimitive);

  spv::StorageClass storage_class;
  if (caps_->get(cap::spirv_version) < 0x10300) {
    storage_class = spv::StorageClassUniform;
  } else {
    storage_class = spv::StorageClassStorageBuffer;
  }

  SType ptr_type = this->get_pointer_type(res_type, storage_class);
  Value ret = new_value(ptr_type, ValueKind::kVariablePtr);
  // OpAccessChain ptr base chunk_idx struct_member_0 slot_word_idx
  ib_.begin(spv::OpAccessChain)
      .add_seq(ptr_type, ret, chunked_buffer, chunk_idx, const_i32_zero_,
               slot_word_idx)
      .commit(&function_);

  return ret;
}

Value IRBuilder::texture_argument(int num_channels,
                                  int num_dimensions,
                                  uint32_t descriptor_set,
                                  uint32_t binding, bool depth) {
  auto texture_type = this->get_sampled_image_type(f32_type(), num_dimensions, depth);
  auto texture_ptr_type =
      get_pointer_type(texture_type, spv::StorageClassUniformConstant);

  Value val = new_value(texture_ptr_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpVariable)
      .add_seq(texture_ptr_type, val, spv::StorageClassUniformConstant)
      .commit(&global_);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);

  this->debug_name(spv::OpName, val, "tex");

  this->global_values.push_back(val);

  return val;
}

Value IRBuilder::texture_array_argument(int num_channels,
                                        int num_dimensions,
                                        uint32_t descriptor_set,
                                        uint32_t binding,
                                        uint32_t array_count) {
  (void)num_channels;
  TI_ASSERT(array_count > 0);
  TI_ERROR_IF(
      !caps_->get(
          cap::spirv_has_sampled_image_array_non_uniform_indexing),
      "Sampled-image descriptor array non-uniform indexing is unavailable");
  declare_capability(spv::CapabilityShaderNonUniform);
  declare_capability(spv::CapabilitySampledImageArrayNonUniformIndexing);
  declare_extension("SPV_EXT_descriptor_indexing");

  const auto texture_type =
      get_sampled_image_type(f32_type(), num_dimensions);
  SType array_type;
  array_type.id = id_counter_++;
  array_type.flag = TypeKind::kPtr;
  array_type.element_type_id = texture_type.id;
  const Value count = uint_immediate_number(t_uint32_, array_count);
  ib_.begin(spv::OpTypeArray)
      .add_seq(array_type, texture_type, count)
      .commit(&global_);

  const auto array_ptr_type =
      get_pointer_type(array_type, spv::StorageClassUniformConstant);
  Value val = new_value(array_ptr_type, ValueKind::kTexture);
  ib_.begin(spv::OpVariable)
      .add_seq(array_ptr_type, val, spv::StorageClassUniformConstant)
      .commit(&global_);
  decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
           descriptor_set);
  decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);
  debug_name(spv::OpName, val, "texture_collection");
  global_values.push_back(val);
  return val;
}

Value IRBuilder::texture_array_access(Value texture_array,
                                      Value index,
                                      int num_dimensions) {
  const auto texture_type =
      get_sampled_image_type(f32_type(), num_dimensions);
  const auto element_ptr_type =
      get_pointer_type(texture_type, spv::StorageClassUniformConstant);
  index = cast(t_uint32_, index);
  // The resource operand (not merely the arithmetic index) is the normative
  // NonUniform decoration target. Redundantly decorating the index also keeps
  // compatibility with older drivers that consumed the early extension form.
  decorate(spv::OpDecorate, index, spv::DecorationNonUniform);
  Value element =
      new_value(element_ptr_type, ValueKind::kNonUniformTexturePtr);
  ib_.begin(spv::OpAccessChain)
      .add_seq(element_ptr_type, element, texture_array, index)
      .commit(&function_);
  decorate(spv::OpDecorate, element, spv::DecorationNonUniform);
  return element;
}

Value IRBuilder::storage_image_argument(int num_channels,
                                        int num_dimensions,
                                        uint32_t descriptor_set,
                                        uint32_t binding,
                                        BufferFormat format) {
  auto texture_type = this->get_storage_image_type(format, num_dimensions);
  auto texture_ptr_type =
      get_pointer_type(texture_type, spv::StorageClassUniformConstant);

  Value val = new_value(texture_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpVariable)
      .add_seq(texture_ptr_type, val, spv::StorageClassUniformConstant)
      .commit(&global_);

  this->decorate(spv::OpDecorate, val, spv::DecorationDescriptorSet,
                 descriptor_set);
  this->decorate(spv::OpDecorate, val, spv::DecorationBinding, binding);

  this->debug_name(spv::OpName, val, "tex");

  this->global_values.push_back(val);

  return val;
}

Value IRBuilder::acceleration_structure_argument(uint32_t descriptor_set,
                                                 uint32_t binding) {
  TI_ERROR_IF(!caps_->get(cap::spirv_has_ray_query),
              "SPIR-V ray query is unavailable on this device");
  declare_capability(spv::CapabilityRayQueryKHR);
  declare_extension("SPV_KHR_ray_query");
  if (t_acceleration_structure_.id == 0) {
    t_acceleration_structure_.id = id_counter_++;
    t_acceleration_structure_.flag = TypeKind::kAccelerationStructure;
    ib_.begin(spv::OpTypeAccelerationStructureKHR)
        .add(t_acceleration_structure_)
        .commit(&global_);
  }
  auto pointer_type = get_pointer_type(
      t_acceleration_structure_, spv::StorageClassUniformConstant);
  Value value = new_value(pointer_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpVariable)
      .add_seq(pointer_type, value, spv::StorageClassUniformConstant)
      .commit(&global_);
  decorate(spv::OpDecorate, value, spv::DecorationDescriptorSet,
           descriptor_set);
  decorate(spv::OpDecorate, value, spv::DecorationBinding, binding);
  debug_name(spv::OpName, value, "acceleration_structure");
  global_values.push_back(value);
  return value;
}

Value IRBuilder::ray_query_initialize(Value acceleration_structure,
                                      const std::vector<Value> &args) {
  TI_ERROR_IF(args.size() != 10,
              "Vulkan ray-query closest-hit expects ten scalar operands");
  TI_ERROR_IF(!caps_->get(cap::spirv_has_ray_query),
              "SPIR-V ray query is unavailable on this device");
  declare_capability(spv::CapabilityRayQueryKHR);
  declare_extension("SPV_KHR_ray_query");
  if (t_ray_query_.id == 0) {
    t_ray_query_.id = id_counter_++;
    t_ray_query_.flag = TypeKind::kRayQuery;
    ib_.begin(spv::OpTypeRayQueryKHR).add(t_ray_query_).commit(&global_);
  }

  const Value accel = load_variable(acceleration_structure,
                                    t_acceleration_structure_);
  const Value origin = make_value(spv::OpCompositeConstruct, t_v3_fp32_,
                                  args[0], args[1], args[2]);
  const Value direction = make_value(spv::OpCompositeConstruct, t_v3_fp32_,
                                     args[3], args[4], args[5]);
  const Value query = alloca_variable(t_ray_query_);
  make_inst(spv::OpRayQueryInitializeKHR, query, accel, args[8], args[9],
            origin, args[6], direction, args[7]);
  return query;
}

Value IRBuilder::ray_query_proceed(Value query) {
  return select(make_value(spv::OpRayQueryProceedKHR, bool_type(), query),
                int_immediate_number(i32_type(), 1),
                int_immediate_number(i32_type(), 0));
}

void IRBuilder::ray_query_confirm(Value query) {
  make_inst(spv::OpRayQueryConfirmIntersectionKHR, query);
}

Value IRBuilder::ray_query_closest(Value acceleration_structure,
                                   const std::vector<Value> &args,
                                   const DataType &result_type,
                                   std::uint32_t result_member_mask) {
  const Value query = ray_query_initialize(acceleration_structure, args);

  const Label loop_header = new_label();
  const Label loop_continue = new_label();
  const Label loop_merge = new_label();
  make_inst(spv::OpBranch, loop_header);
  start_label(loop_header);
  const Value proceed =
      make_value(spv::OpRayQueryProceedKHR, bool_type(), query);
  // Structured loop merges must immediately precede the terminating branch.
  make_inst(spv::OpLoopMerge, loop_merge, loop_continue,
            spv::LoopControlMaskNone);
  make_inst(spv::OpBranchConditional, proceed, loop_continue, loop_merge);
  start_label(loop_continue);
  make_inst(spv::OpBranch, loop_header);
  start_label(loop_merge);

  return ray_query_result(query, result_type, result_member_mask, true);
}

Value IRBuilder::ray_query_result(Value query, const DataType &result_type,
                                  std::uint32_t result_member_mask,
                                  bool is_committed) {
  const Value committed = uint_immediate_number(
      u32_type(),
      is_committed ? spv::RayQueryIntersectionRayQueryCommittedIntersectionKHR
                   : spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR);
  const Value intersection_type = make_value(
      spv::OpRayQueryGetIntersectionTypeKHR, u32_type(), query, committed);
  const Value hit = make_value(
      spv::OpIEqual, bool_type(), intersection_type,
      uint_immediate_number(
          u32_type(),
          is_committed
              ? uint32_t(spv::RayQueryCommittedIntersectionTypeRayQueryCommittedIntersectionTriangleKHR)
              : uint32_t(spv::RayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR)));

  const Value miss_t = float_immediate_number(f32_type(), -1.0);
  const Value miss_index = uint_immediate_number(u32_type(), 0xffffffffu);
  const Value miss_barycentric = float_immediate_number(f32_type(), 0.0);
  const Value miss_front_face = int_immediate_number(i32_type(), 0);

  Value result_t = miss_t;
  Value result_primitive_index = miss_index;
  Value result_instance_id = miss_index;
  Value result_instance_custom_index = miss_index;
  Value result_geometry_index = miss_index;
  Value result_barycentric_u = miss_barycentric;
  Value result_barycentric_v = miss_barycentric;
  Value result_front_face = miss_front_face;

  constexpr std::uint32_t kCommittedMemberMask = 0x1feu;
  if ((result_member_mask & kCommittedMemberMask) != 0) {
    const Label hit_label = new_label();
    const Label hit_merge = new_label();
    const Label miss_parent = current_label();
    make_inst(spv::OpSelectionMerge, hit_merge,
              spv::SelectionControlMaskNone);
    make_inst(spv::OpBranchConditional, hit, hit_label, hit_merge);
    start_label(hit_label);

    Value committed_t = miss_t;
    Value committed_primitive_index = miss_index;
    Value committed_instance_id = miss_index;
    Value committed_instance_custom_index = miss_index;
    Value committed_geometry_index = miss_index;
    Value committed_barycentric_u = miss_barycentric;
    Value committed_barycentric_v = miss_barycentric;
    Value committed_front_face = miss_front_face;
    if ((result_member_mask & (1u << 1)) != 0) {
      committed_t = make_value(spv::OpRayQueryGetIntersectionTKHR,
                               f32_type(), query, committed);
    }
    if ((result_member_mask & (1u << 2)) != 0) {
      committed_primitive_index = make_value(
          spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, u32_type(), query,
          committed);
    }
    if ((result_member_mask & (1u << 3)) != 0) {
      committed_instance_id = make_value(
          spv::OpRayQueryGetIntersectionInstanceIdKHR, u32_type(), query,
          committed);
    }
    if ((result_member_mask & (1u << 4)) != 0) {
      committed_instance_custom_index = make_value(
          spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR, u32_type(),
          query, committed);
    }
    if ((result_member_mask & (1u << 5)) != 0) {
      committed_geometry_index = make_value(
          spv::OpRayQueryGetIntersectionGeometryIndexKHR, u32_type(), query,
          committed);
    }
    if ((result_member_mask & ((1u << 6) | (1u << 7))) != 0) {
      const Value barycentrics = make_value(
          spv::OpRayQueryGetIntersectionBarycentricsKHR, t_v2_fp32_, query,
          committed);
      if ((result_member_mask & (1u << 6)) != 0) {
        committed_barycentric_u = make_value(
            spv::OpCompositeExtract, f32_type(), barycentrics, 0);
      }
      if ((result_member_mask & (1u << 7)) != 0) {
        committed_barycentric_v = make_value(
            spv::OpCompositeExtract, f32_type(), barycentrics, 1);
      }
    }
    if ((result_member_mask & (1u << 8)) != 0) {
      const Value front = make_value(
          spv::OpRayQueryGetIntersectionFrontFaceKHR, bool_type(), query,
          committed);
      committed_front_face =
          select(front, int_immediate_number(i32_type(), 1),
                 int_immediate_number(i32_type(), 0));
    }
    const Label hit_parent = current_label();
    make_inst(spv::OpBranch, hit_merge);
    start_label(hit_merge);

    auto merge_hit_value = [&](std::uint32_t member, const SType &type,
                               const Value &miss_value,
                               const Value &hit_value) -> Value {
      if ((result_member_mask & (1u << member)) == 0) {
        return miss_value;
      }
      auto value = make_phi(type, 2);
      value.set_incoming(0, miss_value, miss_parent);
      value.set_incoming(1, hit_value, hit_parent);
      return value;
    };
    result_t = merge_hit_value(1, f32_type(), miss_t, committed_t);
    result_primitive_index = merge_hit_value(
        2, u32_type(), miss_index, committed_primitive_index);
    result_instance_id = merge_hit_value(
        3, u32_type(), miss_index, committed_instance_id);
    result_instance_custom_index = merge_hit_value(
        4, u32_type(), miss_index, committed_instance_custom_index);
    result_geometry_index = merge_hit_value(
        5, u32_type(), miss_index, committed_geometry_index);
    result_barycentric_u = merge_hit_value(
        6, f32_type(), miss_barycentric, committed_barycentric_u);
    result_barycentric_v = merge_hit_value(
        7, f32_type(), miss_barycentric, committed_barycentric_v);
    result_front_face = merge_hit_value(
        8, i32_type(), miss_front_face, committed_front_face);
  }

  const SType result_stype = from_taichi_type(result_type, false);
  const Value hit_i32 = (result_member_mask & 1u) != 0
                            ? select(hit, int_immediate_number(i32_type(), 1),
                                     int_immediate_number(i32_type(), 0))
                            : int_immediate_number(i32_type(), 0);
  return make_value(
      spv::OpCompositeConstruct, result_stype, hit_i32, result_t,
      result_primitive_index, result_instance_id, result_instance_custom_index,
      result_geometry_index, result_barycentric_u, result_barycentric_v,
      result_front_face);
}

SType IRBuilder::cooperative_matrix_type(const SType &component_type,
                                         std::uint32_t rows,
                                         std::uint32_t columns,
                                         spv::CooperativeMatrixUse use) {
  TI_ERROR_IF(!caps_->get(cap::spirv_has_cooperative_matrix),
              "Cooperative-matrix type requested without device support.");
  declare_capability(spv::CapabilityCooperativeMatrixKHR);
  declare_extension("SPV_KHR_cooperative_matrix");
  const std::string key = fmt::format("{}:{}:{}:{}", component_type.id, rows,
                                      columns, static_cast<std::uint32_t>(use));
  if (const auto found = cooperative_matrix_types_.find(key);
      found != cooperative_matrix_types_.end()) {
    return found->second;
  }

  const Value scope = uint_immediate_number(t_uint32_, spv::ScopeSubgroup);
  const Value row_count = uint_immediate_number(t_uint32_, rows);
  const Value column_count = uint_immediate_number(t_uint32_, columns);
  const Value matrix_use =
      uint_immediate_number(t_uint32_, static_cast<std::uint32_t>(use));
  SType result;
  result.id = id_counter_++;
  result.dt = component_type.dt;
  result.flag = TypeKind::kCooperativeMatrix;
  ib_.begin(spv::OpTypeCooperativeMatrixKHR)
      .add_seq(result, component_type, scope, row_count, column_count,
               matrix_use)
      .commit(&global_);
  cooperative_matrix_types_[key] = result;
  return result;
}

Value IRBuilder::cooperative_matrix_load(const SType &matrix_type,
                                         Value pointer,
                                         spv::CooperativeMatrixLayout layout,
                                         std::uint32_t stride) {
  const Value matrix_layout =
      uint_immediate_number(t_uint32_, static_cast<std::uint32_t>(layout));
  const Value matrix_stride = uint_immediate_number(t_uint32_, stride);
  return make_value(spv::OpCooperativeMatrixLoadKHR, matrix_type, pointer,
                    matrix_layout, matrix_stride);
}

Value IRBuilder::cooperative_matrix_mul_add(
    const SType &result_type,
    Value a,
    Value b,
    Value c,
    spv::CooperativeMatrixOperandsMask operands) {
  Value result = new_value(result_type, ValueKind::kNormal);
  ib_.begin(spv::OpCooperativeMatrixMulAddKHR)
      .add_seq(result_type, result, a, b, c);
  if (operands != spv::CooperativeMatrixOperandsMaskNone) {
    ib_.add(static_cast<std::uint32_t>(operands));
  }
  ib_.commit(&function_);
  return result;
}

void IRBuilder::cooperative_matrix_store(Value pointer,
                                         Value object,
                                         spv::CooperativeMatrixLayout layout,
                                         std::uint32_t stride) {
  const Value matrix_layout =
      uint_immediate_number(t_uint32_, static_cast<std::uint32_t>(layout));
  const Value matrix_stride = uint_immediate_number(t_uint32_, stride);
  make_inst(spv::OpCooperativeMatrixStoreKHR, pointer, object, matrix_layout,
            matrix_stride);
}

Value IRBuilder::sample_texture(Value texture_var,
                                const std::vector<Value> &args,
                                Value lod) {
  auto image = this->load_variable(
      texture_var, this->get_sampled_image_type(f32_type(), args.size()));
  if (texture_var.flag == ValueKind::kNonUniformTexturePtr) {
    decorate(spv::OpDecorate, image, spv::DecorationNonUniform);
  }
  Value uv;
  if (args.size() == 1) {
    uv = args[0];
  } else if (args.size() == 2) {
    uv = make_value(spv::OpCompositeConstruct, t_v2_fp32_, args[0], args[1]);
  } else if (args.size() == 3) {
    uv = make_value(spv::OpCompositeConstruct, t_v3_fp32_, args[0], args[1],
                    args[2]);
  } else {
    TI_ERROR("Unsupported number of texture coordinates");
  }
  uint32_t lod_operand = 0x2;
  auto res_vec4 = make_value(spv::OpImageSampleExplicitLod, t_v4_fp32_, image,
                             uv, lod_operand, lod);
  return res_vec4;
}

Value IRBuilder::sample_texture_grad(Value texture_var,
                                     const std::vector<Value> &args) {
  TI_ASSERT(args.size() == 6);
  auto image = load_variable(texture_var, get_sampled_image_type(f32_type(), 2));
  if (texture_var.flag == ValueKind::kNonUniformTexturePtr) {
    decorate(spv::OpDecorate, image, spv::DecorationNonUniform);
  }
  auto uv = make_value(spv::OpCompositeConstruct, t_v2_fp32_, args[0], args[1]);
  auto dx = make_value(spv::OpCompositeConstruct, t_v2_fp32_, args[2], args[3]);
  auto dy = make_value(spv::OpCompositeConstruct, t_v2_fp32_, args[4], args[5]);
  return make_value(spv::OpImageSampleExplicitLod, t_v4_fp32_, image, uv,
                    static_cast<uint32_t>(spv::ImageOperandsGradMask), dx, dy);
}

Value IRBuilder::sample_texture_compare(Value texture_var,
                                         const std::vector<Value> &args) {
  TI_ASSERT(args.size() == 3);
  auto image = load_variable(texture_var, get_sampled_image_type(f32_type(), 2, true));
  auto uv = make_value(spv::OpCompositeConstruct, t_v2_fp32_, args[0], args[1]);
  const auto zero = float_immediate_number(t_fp32_, 0.0);
  auto comparison = make_value(spv::OpImageSampleDrefExplicitLod, t_fp32_, image,
      uv, args[2], static_cast<uint32_t>(spv::ImageOperandsLodMask), zero);
  // TextureOpStmt uses the existing composite-extract expression contract.
  return make_value(spv::OpCompositeConstruct, t_v4_fp32_, comparison, zero, zero, zero);
}

Value IRBuilder::fetch_texel(Value texture_var,
                             const std::vector<Value> &args,
                             Value lod, bool depth) {
  auto sampled_image = this->load_variable(
      texture_var, this->get_sampled_image_type(f32_type(), args.size(), depth));
  if (texture_var.flag == ValueKind::kNonUniformTexturePtr) {
    decorate(spv::OpDecorate, sampled_image, spv::DecorationNonUniform);
  }

  // OpImageFetch requires operand with OpImageType
  // We have to extract the underlying OpImage from OpSampledImage here
  SType image_type = get_underlying_image_type(f32_type(), args.size(), depth);
  Value image_val = make_value(spv::OpImage, image_type, sampled_image);

  Value uv;
  if (args.size() == 1) {
    uv = args[0];
  } else if (args.size() == 2) {
    uv = make_value(spv::OpCompositeConstruct, t_v2_int_, args[0], args[1]);
  } else if (args.size() == 3) {
    uv = make_value(spv::OpCompositeConstruct, t_v3_int_, args[0], args[1],
                    args[2]);
  } else {
    TI_ERROR("Unsupported number of texture coordinates");
  }
  uint32_t lod_operand = 0x2;
  auto res_vec4 = make_value(spv::OpImageFetch, t_v4_fp32_, image_val, uv,
                             lod_operand, lod);
  return res_vec4;
}

Value IRBuilder::image_load(Value image_var,
                            const std::vector<Value> &args,
                            BufferFormat format) {
  auto image = this->load_variable(image_var, image_var.stype);
  Value uv;
  if (args.size() == 1) {
    uv = args[0];
  } else if (args.size() == 2) {
    uv = make_value(spv::OpCompositeConstruct, t_v2_int_, args[0], args[1]);
  } else if (args.size() == 3) {
    uv = make_value(spv::OpCompositeConstruct, t_v3_int_, args[0], args[1],
                    args[2]);
  } else {
    TI_ERROR("Unsupported number of texture coordinates");
  }
  auto res_vec4 =
      make_value(spv::OpImageRead, get_storage_image_texel_type(format), image,
                 uv);
  return res_vec4;
}

void IRBuilder::image_store(Value image_var,
                            const std::vector<Value> &args,
                            BufferFormat format) {
  auto image = this->load_variable(image_var, image_var.stype);
  Value uv;
  if (args.size() == 1 + 4) {
    uv = args[0];
  } else if (args.size() == 2 + 4) {
    uv = make_value(spv::OpCompositeConstruct, t_v2_int_, args[0], args[1]);
  } else if (args.size() == 3 + 4) {
    uv = make_value(spv::OpCompositeConstruct, t_v3_int_, args[0], args[1],
                    args[2]);
  } else {
    TI_ERROR("Unsupported number of image coordinates");
  }
  int base = args.size() - 4;
  Value data =
      make_value(spv::OpCompositeConstruct,
                 get_storage_image_texel_type(format), args[base],
                 args[base + 1], args[base + 2], args[base + 3]);
  make_inst(spv::OpImageWrite, image, uv, data);
}

Value IRBuilder::workgroup_spec_constant(uint32_t spec_id) {
  auto value = new_value(t_uint32_, ValueKind::kConstant);
  declare_global(spv::OpSpecConstant, t_uint32_, value, 1u);
  decorate(spv::OpDecorate, value, spv::DecorationSpecId, spec_id);
  return value;
}

SType IRBuilder::workgroup_array_type(SType element, Value length) {
  SType array;
  array.id = id_counter_++;
  array.flag = TypeKind::kPtr;
  array.element_type_id = element.id;
  declare_global(spv::OpTypeArray, array, element, length);
  return array;
}

void IRBuilder::set_work_group_size(const std::array<int, 3> group_size,
                                    Value model_x) {
  Value size_x = model_x.id
                     ? model_x
                     : uint_immediate_number(
                           t_uint32_, static_cast<uint64_t>(group_size[0]));
  Value size_y =
      uint_immediate_number(t_uint32_, static_cast<uint64_t>(group_size[1]));
  Value size_z =
      uint_immediate_number(t_uint32_, static_cast<uint64_t>(group_size[2]));

  if (gl_work_group_size_.id == 0) {
    gl_work_group_size_.id = id_counter_++;
  }
  ib_.begin(model_x.id ? spv::OpSpecConstantComposite
                       : spv::OpConstantComposite)
      .add_seq(t_v3_uint_, gl_work_group_size_, size_x, size_y, size_z)
      .commit(&global_);
  this->decorate(spv::OpDecorate, gl_work_group_size_, spv::DecorationBuiltIn,
                 spv::BuiltInWorkgroupSize);
}

Value IRBuilder::get_num_work_groups(uint32_t dim_index) {
  if (gl_num_work_groups_.id == 0) {
    SType ptr_type = this->get_pointer_type(t_v3_uint_, spv::StorageClassInput);
    gl_num_work_groups_ = new_value(ptr_type, ValueKind::kVectorPtr);
    ib_.begin(spv::OpVariable)
        .add_seq(ptr_type, gl_num_work_groups_, spv::StorageClassInput)
        .commit(&global_);
    this->decorate(spv::OpDecorate, gl_num_work_groups_, spv::DecorationBuiltIn,
                   spv::BuiltInNumWorkgroups);
  }
  SType pint_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
  Value ptr = this->make_value(
      spv::OpAccessChain, pint_type, gl_num_work_groups_,
      uint_immediate_number(t_uint32_, static_cast<uint64_t>(dim_index)));

  return this->make_value(spv::OpLoad, t_uint32_, ptr);
}

Value IRBuilder::get_local_invocation_id(uint32_t dim_index) {
  if (gl_local_invocation_id_.id == 0) {
    SType ptr_type = this->get_pointer_type(t_v3_uint_, spv::StorageClassInput);
    gl_local_invocation_id_ = new_value(ptr_type, ValueKind::kVectorPtr);
    ib_.begin(spv::OpVariable)
        .add_seq(ptr_type, gl_local_invocation_id_, spv::StorageClassInput)
        .commit(&global_);
    this->decorate(spv::OpDecorate, gl_local_invocation_id_,
                   spv::DecorationBuiltIn, spv::BuiltInLocalInvocationId);
  }
  SType pint_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
  Value ptr = this->make_value(
      spv::OpAccessChain, pint_type, gl_local_invocation_id_,
      uint_immediate_number(t_uint32_, static_cast<uint64_t>(dim_index)));

  return this->make_value(spv::OpLoad, t_uint32_, ptr);
}

Value IRBuilder::get_global_invocation_id(uint32_t dim_index) {
  if (gl_global_invocation_id_.id == 0) {
    SType ptr_type = this->get_pointer_type(t_v3_uint_, spv::StorageClassInput);
    gl_global_invocation_id_ = new_value(ptr_type, ValueKind::kVectorPtr);
    ib_.begin(spv::OpVariable)
        .add_seq(ptr_type, gl_global_invocation_id_, spv::StorageClassInput)
        .commit(&global_);
    this->decorate(spv::OpDecorate, gl_global_invocation_id_,
                   spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId);
  }
  SType pint_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
  Value ptr = this->make_value(
      spv::OpAccessChain, pint_type, gl_global_invocation_id_,
      uint_immediate_number(t_uint32_, static_cast<uint64_t>(dim_index)));

  return this->make_value(spv::OpLoad, t_uint32_, ptr);
}

Value IRBuilder::get_subgroup_invocation_id() {
  declare_capability(spv::CapabilityGroupNonUniform);
  if (subgroup_local_invocation_id_.id == 0) {
    SType ptr_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
    subgroup_local_invocation_id_ =
        new_value(ptr_type, ValueKind::kVariablePtr);
    ib_.begin(spv::OpVariable)
        .add_seq(ptr_type, subgroup_local_invocation_id_,
                 spv::StorageClassInput)
        .commit(&global_);
    this->decorate(spv::OpDecorate, subgroup_local_invocation_id_,
                   spv::DecorationBuiltIn,
                   spv::BuiltInSubgroupLocalInvocationId);
  }

  return this->make_value(spv::OpLoad, t_uint32_,
                          subgroup_local_invocation_id_);
}

Value IRBuilder::get_subgroup_size() {
  declare_capability(spv::CapabilityGroupNonUniform);
  if (subgroup_size_.id == 0) {
    SType ptr_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
    subgroup_size_ = new_value(ptr_type, ValueKind::kVariablePtr);
    ib_.begin(spv::OpVariable)
        .add_seq(ptr_type, subgroup_size_, spv::StorageClassInput)
        .commit(&global_);
    this->decorate(spv::OpDecorate, subgroup_size_, spv::DecorationBuiltIn,
                   spv::BuiltInSubgroupSize);
  }

  return this->make_value(spv::OpLoad, t_uint32_, subgroup_size_);
}

Value IRBuilder::popcnt(Value x) {
  TI_ASSERT(is_integral(x.stype.dt));
  if (x.stype.dt == PrimitiveType::u1) {
    return x;
  }
  // Use a 32-bit base without depending on maintenance9. OpUConvert
  // zero-extends narrow signed inputs, so only their own bits are counted.
  const int width = data_type_bits(x.stype.dt);
  if (width == 32) {
    return make_value(spv::OpBitCount, x.stype, x);
  }
  auto word_count = [&](Value bits) {
    auto word = make_value(spv::OpUConvert, t_uint32_, bits);
    return make_value(spv::OpBitCount, t_uint32_, word);
  };
  auto count = word_count(x);
  if (width == 64) {
    auto shifted = make_value(spv::OpShiftRightLogical, x.stype, x,
                              uint_immediate_number(t_uint32_, 32));
    count = add(count, word_count(shifted));
  }
  return cast(x.stype, count);
}

#define DEFINE_BUILDER_BINARY_USIGN_OP(_OpName, _Op)   \
  Value IRBuilder::_OpName(Value a, Value b) {         \
    TI_ASSERT(a.stype.id == b.stype.id);               \
    if (is_integral(a.stype.dt)) {                     \
      return make_value(spv::OpI##_Op, a.stype, a, b); \
    } else {                                           \
      TI_ASSERT(is_real(a.stype.dt));                  \
      return make_value(spv::OpF##_Op, a.stype, a, b); \
    }                                                  \
  }

#define DEFINE_BUILDER_BINARY_SIGN_OP(_OpName, _Op)         \
  Value IRBuilder::_OpName(Value a, Value b) {              \
    TI_ASSERT(a.stype.id == b.stype.id);                    \
    if (is_integral(a.stype.dt) && is_signed(a.stype.dt)) { \
      return make_value(spv::OpS##_Op, a.stype, a, b);      \
    } else if (is_integral(a.stype.dt)) {                   \
      return make_value(spv::OpU##_Op, a.stype, a, b);      \
    } else {                                                \
      TI_ASSERT(is_real(a.stype.dt));                       \
      return make_value(spv::OpF##_Op, a.stype, a, b);      \
    }                                                       \
  }

DEFINE_BUILDER_BINARY_USIGN_OP(add, Add);
DEFINE_BUILDER_BINARY_USIGN_OP(sub, Sub);
DEFINE_BUILDER_BINARY_USIGN_OP(mul, Mul);
DEFINE_BUILDER_BINARY_SIGN_OP(div, Div);

Value IRBuilder::mod(Value a, Value b) {
  TI_ASSERT(a.stype.id == b.stype.id);
  if (is_integral(a.stype.dt) && is_signed(a.stype.dt)) {
    // FIXME: figure out why OpSRem does not work
    return sub(a, mul(b, div(a, b)));
  } else if (is_integral(a.stype.dt)) {
    return make_value(spv::OpUMod, a.stype, a, b);
  } else {
    TI_ASSERT(is_real(a.stype.dt));
    return make_value(spv::OpFRem, a.stype, a, b);
  }
}

#define DEFINE_BUILDER_CMP_OP(_OpName, _Op)                                \
  Value IRBuilder::_OpName(Value a, Value b) {                             \
    TI_ASSERT(a.stype.id == b.stype.id);                                   \
    const auto &bool_type = t_bool_; /* TODO: Only scalar supported now */ \
    if (is_integral(a.stype.dt) && is_signed(a.stype.dt)) {                \
      return make_value(spv::OpS##_Op, bool_type, a, b);                   \
    } else if (is_integral(a.stype.dt)) {                                  \
      return make_value(spv::OpU##_Op, bool_type, a, b);                   \
    } else {                                                               \
      TI_ASSERT(is_real(a.stype.dt));                                      \
      return make_value(spv::OpFOrd##_Op, bool_type, a, b);                \
    }                                                                      \
  }

DEFINE_BUILDER_CMP_OP(lt, LessThan);
DEFINE_BUILDER_CMP_OP(le, LessThanEqual);
DEFINE_BUILDER_CMP_OP(gt, GreaterThan);
DEFINE_BUILDER_CMP_OP(ge, GreaterThanEqual);

#define DEFINE_BUILDER_CMP_UOP(_OpName, _Op, _FloatOp)                     \
  Value IRBuilder::_OpName(Value a, Value b) {                             \
    TI_ASSERT(a.stype.id == b.stype.id);                                   \
    const auto &bool_type = t_bool_; /* TODO: Only scalar supported now */ \
    if (a.stype.id == bool_type.id) {                                      \
      return make_value(spv::OpLogical##_Op, bool_type, a, b);             \
    } else if (is_integral(a.stype.dt)) {                                  \
      return make_value(spv::OpI##_Op, bool_type, a, b);                   \
    } else {                                                               \
      TI_ASSERT(is_real(a.stype.dt));                                      \
      return make_value(spv::_FloatOp, bool_type, a, b);                   \
    }                                                                      \
  }

DEFINE_BUILDER_CMP_UOP(eq, Equal, OpFOrdEqual);
DEFINE_BUILDER_CMP_UOP(ne, NotEqual, OpFUnordNotEqual);

#define DEFINE_BUILDER_LOGICAL_OP(_OpName, _Op)                               \
  Value IRBuilder::_OpName(Value a, Value b) {                                \
    TI_ASSERT(a.stype.id == b.stype.id);                                      \
    if (a.stype.id == t_bool_.id) {                                           \
      return make_value(spv::OpLogical##_Op, t_bool_, a, b);                  \
    } else if (is_integral(a.stype.dt)) {                                     \
      Value val_a = make_value(spv::OpINotEqual, t_bool_, a,                  \
                               int_immediate_number(a.stype, 0));             \
      Value val_b = make_value(spv::OpINotEqual, t_bool_, b,                  \
                               int_immediate_number(b.stype, 0));             \
      Value val_ret = make_value(spv::OpLogical##_Op, t_bool_, val_a, val_b); \
      return cast(a.stype, val_ret);                                          \
    } else {                                                                  \
      TI_ERROR("Logical ops on real types are not supported.");               \
      return Value();                                                         \
    }                                                                         \
  }

DEFINE_BUILDER_LOGICAL_OP(logical_and, And);
DEFINE_BUILDER_LOGICAL_OP(logical_or, Or);

Value IRBuilder::bit_field_extract(Value base, Value offset, Value count) {
  TI_ASSERT(is_integral(base.stype.dt));
  TI_ASSERT(is_integral(offset.stype.dt));
  TI_ASSERT(is_integral(count.stype.dt));
  return make_value(spv::OpBitFieldUExtract, base.stype, base, offset, count);
}

Value IRBuilder::select(Value cond, Value a, Value b) {
  TI_ASSERT(a.stype.id == b.stype.id);
  TI_ASSERT(cond.stype.id == t_bool_.id);
  return make_value(spv::OpSelect, a.stype, cond, a, b);
}

Value IRBuilder::cast(const SType &dst_type, Value value) {
  TI_ASSERT(value.stype.id > 0U);
  if (value.stype.id == dst_type.id)
    return value;
  const DataType &from = value.stype.dt;
  const DataType &to = dst_type.dt;
  if (from->is_primitive(PrimitiveTypeID::u1)) {  // Bool
    if (is_integral(to) && is_signed(to)) {       // Bool -> Int
      return select(value, int_immediate_number(dst_type, 1),
                    int_immediate_number(dst_type, 0));
    } else if (is_integral(to) && is_unsigned(to)) {  // Bool -> UInt
      return select(value, uint_immediate_number(dst_type, 1),
                    uint_immediate_number(dst_type, 0));
    } else if (is_real(to)) {  // Bool -> Float
      return make_value(spv::OpConvertUToF, dst_type,
                        select(value, uint_immediate_number(t_uint32_, 1),
                               uint_immediate_number(t_uint32_, 0)));
    } else {
      TI_ERROR("do not support type cast from {} to {}", from.to_string(),
               to.to_string());
      return Value();
    }
  } else if (to->is_primitive(PrimitiveTypeID::u1)) {  // Bool
    if (is_integral(from) && is_signed(from)) {        // Int -> Bool
      return ne(value, int_immediate_number(value.stype, 0));
    } else if (is_integral(from) && is_unsigned(from)) {  // UInt -> Bool
      return ne(value, uint_immediate_number(value.stype, 0));
    } else {
      TI_ERROR("do not support type cast from {} to {}", from.to_string(),
               to.to_string());
      return Value();
    }
  } else if (is_integral(from) && is_integral(to)) {
    auto ret = value;

    if (data_type_bits(from) == data_type_bits(to)) {
      // Same width conversion
      ret = make_value(spv::OpBitcast, dst_type, ret);
    } else {
      // Different width
      // Step 1. Sign extend / truncate value to width of `to`
      // Step 2. Bitcast to signess of `to`
      auto get_signed_type = [](DataType dt) -> DataType {
        // Create a output signed type with the same width as `dt`
        if (data_type_bits(dt) == 8)
          return PrimitiveType::i8;
        else if (data_type_bits(dt) == 16)
          return PrimitiveType::i16;
        else if (data_type_bits(dt) == 32)
          return PrimitiveType::i32;
        else if (data_type_bits(dt) == 64)
          return PrimitiveType::i64;
        else
          return PrimitiveType::unknown;
      };
      auto get_unsigned_type = [](DataType dt) -> DataType {
        // Create a output unsigned type with the same width as `dt`
        if (data_type_bits(dt) == 8)
          return PrimitiveType::u8;
        else if (data_type_bits(dt) == 16)
          return PrimitiveType::u16;
        else if (data_type_bits(dt) == 32)
          return PrimitiveType::u32;
        else if (data_type_bits(dt) == 64)
          return PrimitiveType::u64;
        else
          return PrimitiveType::unknown;
      };

      if (is_signed(from)) {
        ret = make_value(spv::OpSConvert,
                         get_primitive_type(get_signed_type(to)), ret);
      } else {
        ret = make_value(spv::OpUConvert,
                         get_primitive_type(get_unsigned_type(to)), ret);
      }

      ret = make_value(spv::OpBitcast, dst_type, ret);
    }

    return ret;
  } else if (is_real(from) && is_integral(to) &&
             is_signed(to)) {  // Float -> Int
    return make_value(spv::OpConvertFToS, dst_type, value);
  } else if (is_real(from) && is_integral(to) &&
             is_unsigned(to)) {  // Float -> UInt
    return make_value(spv::OpConvertFToU, dst_type, value);
  } else if (is_integral(from) && is_signed(from) &&
             is_real(to)) {  // Int -> Float
    return make_value(spv::OpConvertSToF, dst_type, value);
  } else if (is_integral(from) && is_unsigned(from) &&
             is_real(to)) {  // UInt -> Float
    return make_value(spv::OpConvertUToF, dst_type, value);
  } else if (is_real(from) && is_real(to)) {  // Float -> Float
    return make_value(spv::OpFConvert, dst_type, value);
  } else {
    TI_ERROR("do not support type cast from {} to {}", from.to_string(),
             to.to_string());
    return Value();
  }
}

Value IRBuilder::alloca_variable(const SType &type) {
  SType ptr_type = get_pointer_type(type, spv::StorageClassFunction);
  Value ret = new_value(ptr_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, ret, spv::StorageClassFunction)
      .commit(&func_header_);
  return ret;
}

Value IRBuilder::alloca_workgroup_array(const SType &arr_type) {
  SType ptr_type = get_pointer_type(arr_type, spv::StorageClassWorkgroup);
  Value ret = new_value(ptr_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpVariable)
      .add_seq(ptr_type, ret, spv::StorageClassWorkgroup)
      .commit(&global_);
  return ret;
}

Value IRBuilder::load_variable(Value pointer, const SType &res_type) {
  TI_ASSERT(pointer.flag == ValueKind::kVariablePtr ||
            pointer.flag == ValueKind::kStructArrayPtr ||
            pointer.flag == ValueKind::kNonUniformTexturePtr ||
            pointer.flag == ValueKind::kPhysicalPtr);
  // Only constant-index addresses into the immutable dispatch parameter
  // buffer are registered here. Array contents and physical loads stay live.
  Value *cached = nullptr;
  if (dispatch_uniform_ && dispatch_cache_label_ == curr_label_.id) {
    auto it = dispatch_loads_.find(pointer.id);
    if (it != dispatch_loads_.end()) {
      cached = &it->second;
      if (cached->id && cached->stype.id == res_type.id)
        return *cached;
    }
  }
  Value ret = new_value(res_type, ValueKind::kNormal);
  if (cached)
    *cached = ret;
  if (pointer.flag == ValueKind::kPhysicalPtr) {
    uint32_t alignment = uint32_t(get_primitive_type_size(res_type.dt));
    ib_.begin(spv::OpLoad)
        .add_seq(res_type, ret, pointer, spv::MemoryAccessAlignedMask,
                 alignment)
        .commit(&function_);
  } else {
    ib_.begin(spv::OpLoad).add_seq(res_type, ret, pointer).commit(&function_);
  }
  return ret;
}
void IRBuilder::store_variable(Value pointer, Value value) {
  TI_ASSERT(pointer.flag == ValueKind::kVariablePtr ||
            pointer.flag == ValueKind::kPhysicalPtr);
  TI_ASSERT(value.stype.id == pointer.stype.element_type_id);
  if (pointer.flag == ValueKind::kPhysicalPtr) {
    uint32_t alignment = uint32_t(get_primitive_type_size(value.stype.dt));
    ib_.begin(spv::OpStore)
        .add_seq(pointer, value, spv::MemoryAccessAlignedMask, alignment)
        .commit(&function_);
  } else {
    ib_.begin(spv::OpStore).add_seq(pointer, value).commit(&function_);
  }
}

void IRBuilder::register_value(std::string name, Value value) {
  auto it = value_name_tbl_.find(name);
  if (it != value_name_tbl_.end() && it->second.flag != ValueKind::kConstant) {
    TI_ERROR("{} already exists.", name);
  }
  if (!omit_value_names_) {
    this->debug_name(spv::OpName, value,
                     fmt::format("{}_{}", name, value.stype.dt.to_string()));
  }
  value_name_tbl_[name] = value;
}

Value IRBuilder::query_value(std::string name) const {
  auto it = value_name_tbl_.find(name);
  if (it != value_name_tbl_.end()) {
    return it->second;
  }
  TI_ERROR("Value \"{}\" does not yet exist.", name);
}

bool IRBuilder::check_value_existence(const std::string &name) const {
  return value_name_tbl_.find(name) != value_name_tbl_.end();
}

Value IRBuilder::float_atomic(AtomicOpType op_type,
                              Value addr_ptr,
                              Value data,
                              const DataType &dt) {
  if (op_type == AtomicOpType::add) {
    return atomic_operation(
        addr_ptr, data, [&](Value lhs, Value rhs) { return add(lhs, rhs); },
        dt);
  } else if (op_type == AtomicOpType::sub) {
    return atomic_operation(
        addr_ptr, data, [&](Value lhs, Value rhs) { return sub(lhs, rhs); },
        dt);
  } else if (op_type == AtomicOpType::mul) {
    return atomic_operation(
        addr_ptr, data, [&](Value lhs, Value rhs) { return mul(lhs, rhs); },
        dt);
  } else if (op_type == AtomicOpType::min) {
    return atomic_operation(
        addr_ptr, data,
        [&](Value lhs, Value rhs) {
          return call_glsl450(get_primitive_type(dt), /*FMin*/ 37, lhs, rhs);
        },
        dt);
  } else if (op_type == AtomicOpType::max) {
    return atomic_operation(
        addr_ptr, data,
        [&](Value lhs, Value rhs) {
          return call_glsl450(get_primitive_type(dt), /*FMax*/ 40, lhs, rhs);
        },
        dt);
  } else {
    TI_NOT_IMPLEMENTED
  }
}

Value IRBuilder::integer_atomic(AtomicOpType op_type,
                                Value addr_ptr,
                                Value data,
                                const DataType &dt) {
  if (op_type == AtomicOpType::mul) {
    return atomic_operation(
        addr_ptr, data, [&](Value lhs, Value rhs) { return mul(lhs, rhs); },
        dt);
  } else {
    TI_NOT_IMPLEMENTED
  }
}

void IRBuilder::require_int64_atomics(bool shared) {
  const auto required = shared ? cap::spirv_has_shared_atomic_int64
                               : cap::spirv_has_atomic_int64;
  TI_ERROR_IF(!caps_->get(required),
              "64-bit atomic updates require device capability '{}'",
              to_string(required));
  declare_capability(spv::CapabilityInt64Atomics);
}

Value IRBuilder::atomic_operation(Value addr_ptr,
                                  Value data,
                                  std::function<Value(Value, Value)> op,
                                  const DataType &dt) {
  if (data_type_bits(dt) == 64) {
    require_int64_atomics(
        addr_ptr.stype.storage_class == spv::StorageClassWorkgroup);
  }
  SType out_type = get_primitive_type(dt);
  // Workgroup integer pointers retain their signedness. CAS operands and
  // results must have the pointer's physical element type.
  SType res_type = addr_ptr.stype.element_type_id == out_type.id
                       ? out_type
                       : get_primitive_uint_type(dt);
  const auto as_type = [&](const SType &type, const Value &value) {
    return value.stype.id == type.id ? value
                                     : make_value(spv::OpBitcast, type, value);
  };
  Value ret_val_int = alloca_variable(res_type);
  const bool reuse_seen = use_cas32_add_zero(addr_ptr);
  if (reuse_seen)
    store_variable(ret_val_int, read_cas32_by_add(addr_ptr));

  // do-while
  Label head = new_label();
  Label body = new_label();
  Label branch_true = new_label();
  Label branch_false = new_label();
  Label merge = new_label();
  Label exit = new_label();

  make_inst(spv::OpBranch, head);
  start_label(head);
  make_inst(spv::OpLoopMerge, branch_true, merge, 0);
  make_inst(spv::OpBranch, body);
  make_inst(spv::OpLabel, body);
  // while (true)
  {
    // A failed CAS already returns the value observed at the destination.
    // The same slot carries the successful pre-update value to the caller.
    Value old_val = reuse_seen
                        ? load_variable(ret_val_int, res_type)
                        : make_value(spv::OpAtomicLoad, res_type, addr_ptr,
                                     const_i32_one_, const_i32_zero_);
    Value old_data_value = as_type(out_type, old_val);
    Value new_data_value = op(old_data_value, data);
    Value new_val = as_type(res_type, new_data_value);
    Value loaded = make_value(
        spv::OpAtomicCompareExchange, res_type, addr_ptr,
        /*scope=*/const_i32_one_, /*semantics if equal=*/const_i32_zero_,
        /*semantics if unequal=*/const_i32_zero_, new_val, old_val);
    // bool ok = (loaded == old);
    Value ok = make_value(spv::OpIEqual, t_bool_, loaded, old_val);
    // int ret_val_int = loaded;
    store_variable(ret_val_int, loaded);
    // if (ok)
    make_inst(spv::OpSelectionMerge, branch_false, 0);
    make_inst(spv::OpBranchConditional, ok, branch_true, branch_false);
    {
      make_inst(spv::OpLabel, branch_true);
      make_inst(spv::OpBranch, exit);
    }
    // else
    {
      make_inst(spv::OpLabel, branch_false);
      make_inst(spv::OpBranch, merge);
    }
    // continue;
    make_inst(spv::OpLabel, merge);
    make_inst(spv::OpBranch, head);
  }
  start_label(exit);

  return as_type(out_type, load_variable(ret_val_int, res_type));
}

Value IRBuilder::rand_u32(Value global_tmp_) {
  if (!init_rand_) {
    init_random_function(global_tmp_);
  }

  Value _11u = uint_immediate_number(t_uint32_, 11u);
  Value _19u = uint_immediate_number(t_uint32_, 19u);
  Value _8u = uint_immediate_number(t_uint32_, 8u);
  Value _1000000007u = uint_immediate_number(t_uint32_, 1000000007u);
  Value tmp0 = load_variable(rand_x_, t_uint32_);
  Value tmp1 = make_value(spv::OpShiftLeftLogical, t_uint32_, tmp0, _11u);
  Value tmp_t = make_value(spv::OpBitwiseXor, t_uint32_, tmp0, tmp1);  // t
  store_variable(rand_x_, load_variable(rand_y_, t_uint32_));
  store_variable(rand_y_, load_variable(rand_z_, t_uint32_));
  Value tmp_w = load_variable(rand_w_, t_uint32_);  // reuse w
  store_variable(rand_z_, tmp_w);
  Value tmp2 = make_value(spv::OpShiftRightLogical, t_uint32_, tmp_w, _19u);
  Value tmp3 = make_value(spv::OpBitwiseXor, t_uint32_, tmp_w, tmp2);
  Value tmp4 = make_value(spv::OpShiftRightLogical, t_uint32_, tmp_t, _8u);
  Value tmp5 = make_value(spv::OpBitwiseXor, t_uint32_, tmp_t, tmp4);
  Value new_w = make_value(spv::OpBitwiseXor, t_uint32_, tmp3, tmp5);
  store_variable(rand_w_, new_w);
  Value val = make_value(spv::OpIMul, t_uint32_, new_w, _1000000007u);

  return val;
}

Value IRBuilder::rand_f32(Value global_tmp_, int significand_bits) {
  if (!init_rand_) {
    init_random_function(global_tmp_);
  }

  TI_ASSERT(significand_bits == 11 || significand_bits == 24);
  // Keep only bits that the destination can represent exactly. Converting
  // UINT32_MAX directly to f32, or rounding f32 to f16, can otherwise yield 1.
  Value scale =
      float_immediate_number(t_fp32_, 1.0f / (1u << significand_bits));
  Value tmp0 = make_value(
      spv::OpShiftRightLogical, t_uint32_, rand_u32(global_tmp_),
      uint_immediate_number(t_uint32_, 32 - significand_bits));
  Value tmp1 = cast(t_fp32_, tmp0);
  Value val = mul(tmp1, scale);

  return val;
}

Value IRBuilder::rand_i32(Value global_tmp_) {
  if (!init_rand_) {
    init_random_function(global_tmp_);
  }

  Value tmp0 = rand_u32(global_tmp_);
  Value val = cast(t_int32_, tmp0);
  return val;
}

Value IRBuilder::get_const(const SType &dtype,
                           const uint64_t *pvalue,
                           bool cache) {
  auto key = std::make_pair(dtype.id, pvalue[0]);
  if (cache) {
    auto it = const_tbl_.find(key);
    if (it != const_tbl_.end()) {
      return it->second;
    }
  }

  TI_WARN_IF(dtype.flag != TypeKind::kPrimitive,
             "Trying to get const with dtype.flag={} , .dt={}", int(dtype.flag),
             dtype.dt.to_string());
  Value ret = new_value(dtype, ValueKind::kConstant);
  if (dtype.dt->is_primitive(PrimitiveTypeID::u1)) {
    // bool type
    if (*pvalue) {
      ib_.begin(spv::OpConstantTrue).add_seq(dtype, ret);
    } else {
      ib_.begin(spv::OpConstantFalse).add_seq(dtype, ret);
    }
  } else {
    // Integral/floating-point types.
    ib_.begin(spv::OpConstant).add_seq(dtype, ret);
    uint64_t mask = 0xFFFFFFFFUL;
    ib_.add(static_cast<uint32_t>(pvalue[0] & mask));
    if (data_type_bits(dtype.dt) > 32) {
      if (is_integral(dtype.dt)) {
        int64_t sign_mask = 0xFFFFFFFFL;
        const int64_t *sign_ptr = reinterpret_cast<const int64_t *>(pvalue);
        ib_.add(static_cast<uint32_t>((sign_ptr[0] >> 32L) & sign_mask));
      } else {
        ib_.add(static_cast<uint32_t>((pvalue[0] >> 32UL) & mask));
      }
    }
  }

  ib_.commit(&global_);
  if (cache) {
    const_tbl_[key] = ret;
  }
  return ret;
}

SType IRBuilder::declare_primitive_type(DataType dt) {
  SType t;
  t.id = id_counter_++;
  t.dt = dt;
  t.flag = TypeKind::kPrimitive;

  dt.set_is_pointer(false);
  if (dt->is_primitive(PrimitiveTypeID::u1))
    ib_.begin(spv::OpTypeBool).add(t).commit(&global_);
  else if (is_real(dt))
    ib_.begin(spv::OpTypeFloat).add_seq(t, data_type_bits(dt)).commit(&global_);
  else if (is_integral(dt))
    ib_.begin(spv::OpTypeInt)
        .add_seq(t, data_type_bits(dt), static_cast<int>(is_signed(dt)))
        .commit(&global_);
  else {
    TI_ERROR("Type {} not supported.", dt->to_string());
  }

  return t;
}

void IRBuilder::init_random_function(Value global_tmp_) {
  // variables declare
  SType local_type = get_pointer_type(t_uint32_, spv::StorageClassPrivate);
  rand_x_ = new_value(local_type, ValueKind::kVariablePtr);
  rand_y_ = new_value(local_type, ValueKind::kVariablePtr);
  rand_z_ = new_value(local_type, ValueKind::kVariablePtr);
  rand_w_ = new_value(local_type, ValueKind::kVariablePtr);
  global_values.push_back(rand_x_);
  global_values.push_back(rand_y_);
  global_values.push_back(rand_z_);
  global_values.push_back(rand_w_);
  ib_.begin(spv::OpVariable)
      .add_seq(local_type, rand_x_, spv::StorageClassPrivate)
      .commit(&global_);
  ib_.begin(spv::OpVariable)
      .add_seq(local_type, rand_y_, spv::StorageClassPrivate)
      .commit(&global_);
  ib_.begin(spv::OpVariable)
      .add_seq(local_type, rand_z_, spv::StorageClassPrivate)
      .commit(&global_);
  ib_.begin(spv::OpVariable)
      .add_seq(local_type, rand_w_, spv::StorageClassPrivate)
      .commit(&global_);
  debug_name(spv::OpName, rand_x_, "_rand_x");
  debug_name(spv::OpName, rand_y_, "_rand_y");
  debug_name(spv::OpName, rand_z_, "_rand_z");
  debug_name(spv::OpName, rand_w_, "_rand_w");
  SType gtmp_type = get_pointer_type(t_uint32_, global_tmp_.stype.storage_class);
  Value rand_gtmp_ = new_value(gtmp_type, ValueKind::kVariablePtr);
  debug_name(spv::OpName, rand_gtmp_, "rand_gtmp");

  // Entry-block variable declarations may still be emitted after the first
  // random expression. Seed the generator before ordinary instructions while
  // leaving the declaration section open for those later locals.
  auto &seed = func_prologue_;
  auto load_var = [&](Value pointer, const SType &res_type) {
    TI_ASSERT(pointer.flag == ValueKind::kVariablePtr ||
              pointer.flag == ValueKind::kStructArrayPtr);
    Value ret = new_value(res_type, ValueKind::kNormal);
    ib_.begin(spv::OpLoad)
        .add_seq(res_type, ret, pointer)
        .commit(&seed);
    return ret;
  };

  auto store_var = [&](Value pointer, Value value) {
    TI_ASSERT(pointer.flag == ValueKind::kVariablePtr);
    TI_ASSERT(value.stype.id == pointer.stype.element_type_id);
    ib_.begin(spv::OpStore).add_seq(pointer, value).commit(&seed);
  };

  Value counter_index = int_immediate_number(t_uint32_, kRandomCounterWord);

  // init_rand_ segment (inline to main)
  // The offloader reserves this word outside compiler-owned temporaries.
  ib_.begin(spv::OpAccessChain)
      .add_seq(gtmp_type, rand_gtmp_, global_tmp_, const_i32_zero_, counter_index)
      .commit(&seed);
  // Get gl_GlobalInvocationID.x, assert it has be visited
  // (in generate_serial_kernel/generate_range_for_kernel
  SType pint_type = this->get_pointer_type(t_uint32_, spv::StorageClassInput);
  Value tmp0 = new_value(pint_type, ValueKind::kVariablePtr);
  ib_.begin(spv::OpAccessChain)
      .add_seq(pint_type, tmp0, gl_global_invocation_id_,
               uint_immediate_number(t_uint32_, 0))
      .commit(&seed);
  Value tmp1 = load_var(tmp0, t_uint32_);
  Value tmp2 = new_value(t_uint32_, ValueKind::kNormal);
  // Claim the counter value atomically. A separate load followed by an
  // increment races with other invocations, even when invocation IDs are
  // also mixed into the seed. Relaxed device scope is sufficient: this
  // counter does not publish any other memory.
  ib_.begin(spv::OpAtomicIIncrement)
      .add_seq(t_uint32_, tmp2, rand_gtmp_, const_i32_one_, const_i32_zero_)
      .commit(&seed);
  // Constant y and z couple the low bits of draws 1 and 3 across lanes.
  // Expand the claimed counter with the bijective MurmurHash3 finalizer
  // at distinct Weyl offsets. This also excludes an all-zero state.
  auto op = [&](spv::Op code, Value a, Value b) {
    Value result = new_value(t_uint32_, ValueKind::kNormal);
    ib_.begin(code).add_seq(t_uint32_, result, a, b).commit(&seed);
    return result;
  };
  auto word = [&](uint32_t x) { return uint_immediate_number(t_uint32_, x); };
  auto mix = [&](Value x) {
    auto fold = [&](Value v, uint32_t shift) {
      return op(spv::OpBitwiseXor, v,
                op(spv::OpShiftRightLogical, v, word(shift)));
    };
    x = op(spv::OpIMul, fold(x, 16), word(0x85ebca6bu));
    x = op(spv::OpIMul, fold(x, 13), word(0xc2b2ae35u));
    return fold(x, 16);
  };
  constexpr uint32_t step = 0x9e3779b9u;
  store_var(rand_x_, mix(tmp2));
  store_var(rand_y_, mix(op(spv::OpIAdd, tmp2, word(step))));
  store_var(rand_z_, mix(op(spv::OpIAdd, tmp2, word(step + step))));
  store_var(rand_w_, op(spv::OpIAdd, word(88675123u),
                        op(spv::OpIMul, tmp1, word(step))));

  init_rand_ = true;
}

Value IRBuilder::make_access_chain(const SType &out_type,
                                   Value base,
                                   const std::vector<int> &indices) {
  Value *cached = nullptr;
  if (dispatch_uniform_ && base.id == dispatch_uniform_) {
    if (dispatch_cache_label_ != curr_label_.id) {
      dispatch_addresses_.clear();
      dispatch_loads_.clear();
      dispatch_cache_label_ = curr_label_.id;
    }
    cached = &dispatch_addresses_[{out_type.id, indices}];
    if (cached->id)
      return *cached;
  }
  Value ret = new_value(out_type, ValueKind::kVariablePtr);
  if (cached) {
    *cached = ret;
    dispatch_loads_.try_emplace(ret.id);
  }
  std::vector<Value> index_values;
  for (auto &ind : indices) {
    index_values.push_back(int_immediate_number(t_int32_, ind));
  }
  ib_.begin(spv::OpAccessChain).add_seq(out_type, ret, base);
  for (auto &ind : index_values) {
    ib_.add(ind);
  }
  ib_.commit(&function_);
  return ret;
}

}  // namespace spirv
}  // namespace taichi::lang
