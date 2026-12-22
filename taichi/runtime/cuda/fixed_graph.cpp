#include "taichi/runtime/cuda/fixed_graph.h"
#include "taichi/runtime/cuda/retired_allocation.h"
#include "taichi/program/runtime_fault.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include "taichi/rhi/cuda/graph_region_builder.h"
#include "taichi/rhi/cuda/primitives/graph_ptx.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#include "taichi/runtime/cuda/sparse_runtime_view.h"
#include "taichi/runtime/cuda/execution_domain.h"
#include "taichi/runtime/cuda/bounded_graph.h"
#include "taichi/runtime/cuda/range_graph.h"
#include "taichi/runtime/cuda/parallel_graph.h"
#include "taichi/runtime/cuda/predicate_graph.h"

namespace taichi::lang::cuda {
namespace {
std::atomic<std::uint64_t> next_instance_identity{1};
}
struct FixedGraph::State final : RuntimeClient, RuntimeCompletionResources {
  struct SelectedControl {
    NestedPredicateGraphControls controls;
    bool masked{false};
    std::uint32_t *gates{nullptr};
    std::size_t gate_bytes{0};
    void release(bool backend_safe, void *cleanup_stream = nullptr) {
      controls.release(backend_safe, cleanup_stream);
      if (backend_safe && gates)
        free_retired_allocation(gates, cleanup_stream);
      gates = nullptr;
    }
  };
  std::shared_ptr<RuntimeFaultDomain> fault_domain;
  std::shared_ptr<void> operands;
  std::shared_ptr<RuntimeCompletionResources> instance_operands;
  std::uint64_t instance_identity{0};
  std::atomic<bool> retired{false};
  bool independent{false};
  bool preparation_started{false};
  std::mutex retirement_mutex;
  std::exception_ptr retirement_error;
  void *temporaries{nullptr};
  std::uintptr_t temporary_storage_identity{0};
  std::size_t temporary_bytes{0};
  bool binding_frame{false};
  bool native_only{false};
  std::atomic<bool> retained_claimed{false};
  CUgraph graph{nullptr};
  CUgraphExec executable{nullptr};
  void *stream{nullptr};
  void *arguments{nullptr};
  void *parameter_staging{nullptr};
  std::shared_ptr<void> parameter_storage;
  void *parameter_upload_function{nullptr};
  std::size_t parameter_count{0};
  struct ParameterUpload {
    std::size_t source, destination, bytes;
  };
  std::vector<ParameterUpload> parameter_uploads;
  CudaGraphConditionalControl64 *controls{nullptr};
  BoundedGraphControls bounded;
  RangeGraphControls range;
  std::vector<std::unique_ptr<ParallelGraphCapture>> parallel;
  std::vector<std::unique_ptr<SelectedControl>> selected_controls;
  std::size_t control_bytes{0};
  std::size_t bytes{0};
  std::size_t nodes{0};
  std::size_t capture_bytes{0};
  std::vector<std::shared_ptr<CudaGraphCaptureResources>> capture_resources;
  // Remain alive through executable retirement, including parent ownership.
  std::vector<std::shared_ptr<void>> sparse_replay_leases;
  KernelLauncher::SparseAccess sparse_access;
  std::vector<std::uint8_t> host_arguments;
  bool capturing{false};
  std::atomic<bool> submitted{false};
  void release_selected(bool backend_safe, void *cleanup_stream = nullptr) {
    for (const auto &region : selected_controls)
      region->release(backend_safe, cleanup_stream);
  }
  std::size_t retained_resource_count(
      std::uint32_t kind) const noexcept override {
    const auto retained = std::atomic_load(&instance_operands);
    return retained ? retained->retained_resource_count(kind) : 0;
  }
  ~State() override {
    try {
      retire();
    } catch (...) {
      // An independent state with failed retirement is retained/quarantined
      // by its domain. Unregistered states have created no backend resources.
    }
  }
  void retire() override {
    if (independent) {
      retire_independent();
      return;
    }
    if (retired.exchange(true))
      return;
    bool backend_safe = false;
    if (fault_domain &&
        (!fault_domain->backend_calls_safe() ||
         fault_domain->state() == RuntimeLifecycleState::kFinalized)) {
      for (const auto &resource : capture_resources)
        resource->release(false);
      bounded.release(false);
      range.release(false);
      release_selected(false);
      for (const auto &region : parallel)
        region->release(false);
      return;
    }
    try {
      auto &cuda = CUDAContext::get_instance();
      auto guard = cuda.get_guard();
      auto lock = cuda.get_submission_lock_guard();
      auto &driver = CUDADriver::get_instance();
      backend_safe = true;
      bool may_call = true;
      auto observe = [&](std::uint32_t result, const char *operation) {
        if (result == CUDA_SUCCESS)
          return;
        backend_safe = false;
        if (classify_cuda_driver_error(result) ==
            BackendErrorClassification::kFatal)
          may_call = false;
        if (fault_domain)
          fault_domain->report_backend_error(
              BackendRuntimeError(Arch::cuda, result, operation,
                                  "Fixed CUDA graph retirement failed"),
              0);
      };
      // Cleanup also handles construction failure without publishing a partial
      // executable. No default-stream wait is needed for an unused graph.
      if (capturing)
        observe(driver.stream_end_capture.call(stream, &graph), "end capture");
      if (may_call && submitted)
        observe(driver.stream_synchronize.call(nullptr), "wait graph replay");
      if (may_call && stream)
        observe(driver.stream_synchronize.call(stream),
                "wait graph preparation");
      if (may_call && executable)
        observe(driver.graph_exec_destroy.call(executable),
                "destroy graph executable");
      if (may_call && graph)
        observe(driver.graph_destroy.call(graph), "destroy graph");
      for (const auto &resource : capture_resources)
        resource->release(backend_safe);
      capture_resources.clear();
      bounded.release(backend_safe);
      range.release(backend_safe);
      release_selected(backend_safe);
      for (const auto &region : parallel)
        region->release(backend_safe);
      if (backend_safe && controls)
        observe(driver.mem_free.call(controls), "free graph control");
      if (backend_safe && arguments)
        observe(driver.mem_free.call(arguments), "free graph arguments");
      if (backend_safe && parameter_staging) {
        observe(driver.mem_free_host.call(parameter_staging),
                "free graph parameter staging");
        parameter_staging = nullptr;
      }
      if (may_call && stream)
        observe(driver.stream_destroy.call(stream), "destroy graph stream");
    } catch (const BackendRuntimeError &error) {
      if (fault_domain)
        fault_domain->report_backend_error(error, 0);
      for (const auto &resource : capture_resources)
        resource->release(false);
      capture_resources.clear();
      bounded.release(false);
      range.release(false);
      release_selected(false);
      for (const auto &region : parallel)
        region->release(false);
    } catch (...) {
      // Cleanup must not throw while unwinding a driver failure.
      for (const auto &resource : capture_resources)
        resource->release(false);
      capture_resources.clear();
      bounded.release(false);
      range.release(false);
      release_selected(false);
      for (const auto &region : parallel)
        region->release(false);
    }
  }
  void retire_independent() {
    std::lock_guard<std::mutex> lock(retirement_mutex);
    if (retirement_error)
      std::rethrow_exception(retirement_error);
    if (retired.exchange(true))
      return;
    if (!preparation_started) {
      std::atomic_store(&instance_operands,
                        std::shared_ptr<RuntimeCompletionResources>{});
      return;
    }
    try {
      if (!fault_domain->backend_calls_safe() ||
          fault_domain->state() == RuntimeLifecycleState::kFinalized)
        throw std::runtime_error(
            "Cannot retire CUDA execution instance after backend failure");
      auto guard = CUDAContext::get_instance().get_guard();
      auto &driver = CUDADriver::get_instance();
      const auto check = [](std::uint32_t result, const char *operation) {
        if (result != CUDA_SUCCESS)
          throw BackendRuntimeError(
              Arch::cuda, result, operation,
              "CUDA execution instance retirement failed");
      };
      // The logical instance's last prefix (or domain close) drained replay.
      // Construction failure may still have
      // work on the private preparation stream; never wait under a global
      // submission lock or release operands before this prefix is proven.
      if (capturing) {
        check(driver.stream_end_capture.call(stream, &graph), "end capture");
        capturing = false;
      }
      if (stream)
        check(driver.stream_synchronize.call_concurrent(stream),
              "wait instance preparation");
      if (executable) {
        check(driver.graph_exec_destroy.call(executable),
              "destroy instance executable");
        executable = nullptr;
      }
      if (graph) {
        check(driver.graph_destroy.call(graph), "destroy instance graph");
        graph = nullptr;
      }
      for (const auto &resource : capture_resources)
        resource->release(true);
      capture_resources.clear();
      bounded.release(true, stream);
      range.release(true, stream);
      release_selected(true, stream);
      for (const auto &region : parallel)
        region->release(true);
      const auto free = [&](void *pointer) {
        if (pointer)
          free_retired_allocation(pointer, stream);
      };
      free(controls);
      controls = nullptr;
      free(arguments);
      arguments = nullptr;
      if (parameter_staging) {
        parameter_storage.reset();
        parameter_staging = nullptr;
      }
      free(temporaries);
      temporaries = nullptr;
      if (stream) {
        check(driver.stream_synchronize.call_concurrent(stream),
              "wait instance storage release");
        check(driver.stream_destroy.call(stream), "destroy preparation stream");
        stream = nullptr;
      }
      sparse_replay_leases.clear();
      std::atomic_store(&instance_operands,
                        std::shared_ptr<RuntimeCompletionResources>{});
    } catch (...) {
      retirement_error = std::current_exception();
      // Keep all remaining code/storage owners. The domain retains this state
      // and propagates the first error; repeat close cannot report success.
      try {
        std::rethrow_exception(retirement_error);
      } catch (const BackendRuntimeError &error) {
        fault_domain->report_backend_error(error, 0);
      } catch (...) {
      }
      std::rethrow_exception(retirement_error);
    }
  }
};

bool FixedGraph::available() {
  auto &driver = CUDADriver::get_instance();
  return driver.stream_begin_capture.available() &&
         driver.stream_end_capture.available() &&
         driver.graph_instantiate_with_flags.available() &&
         driver.graph_launch.available();
}

bool FixedGraph::conditional_control_available() {
  return available() && GraphRegionBuilder::available() &&
         driver_graph_conditional_setter_compiled();
}

FixedGraph::FixedGraph(const std::vector<Dispatch> &dispatches,
                       std::shared_ptr<RuntimeFaultDomain> fault_domain)
    : FixedGraph(std::vector<Operation>(dispatches.begin(), dispatches.end()),
                 std::move(fault_domain)) {
}

FixedGraph::FixedGraph(const std::vector<Operation> &operations,
                       std::shared_ptr<RuntimeFaultDomain> fault_domain)
    : FixedGraph(operations, std::move(fault_domain), {}, false) {
}

FixedGraph::FixedGraph(
    const std::vector<Operation> &operations,
    std::shared_ptr<RuntimeFaultDomain> fault_domain,
    std::shared_ptr<void> operands,
    bool binding_frame,
    std::shared_ptr<ExecutionDomain> domain,
    std::shared_ptr<RuntimeCompletionResources> instance_operands,
    std::vector<std::shared_ptr<RuntimeClient>> *parts,
    ExecutionDomain *allocation_domain)
    : state_(std::make_shared<State>()), domain_(std::move(domain)) {
  if (domain_ || parts) {
    if (!fault_domain || (domain_ && !domain_->belongs_to(fault_domain)) ||
        (domain_ && parts) || !instance_operands)
      throw std::invalid_argument(
          "CUDA execution instance requires matching domain and operand "
          "owners");
    state_->independent = true;
    state_->instance_identity =
        next_instance_identity.fetch_add(1, std::memory_order_relaxed);
    state_->instance_operands = std::move(instance_operands);
  }
  state_->fault_domain = std::move(fault_domain);
  state_->operands = std::move(operands);
  state_->binding_frame = binding_frame;
  if (state_->fault_domain)
    state_->fault_domain->throw_if_submission_disallowed("prepare CUDA graph");
  if (state_->independent && !parts) {
    std::unordered_set<const void *> active;
    std::function<void(const std::vector<Operation> &)> validate;
    validate = [&](const auto &steps) {
      for (const auto &step : steps) {
        if (const auto *dispatch = std::get_if<Dispatch>(&step)) {
          if (!dispatch->external) {
            if (!dispatch->launcher)
              throw std::invalid_argument("CUDA dispatch has no launcher");
            // Standalone instances do not own a public preparation's views.
            if (dispatch->runtime_view)
              throw std::invalid_argument(
                  "CUDA runtime view requires its enclosing prepared owner");
            dispatch->launcher->validate_execution_domain(dispatch->handle);
          }
          continue;
        }
        std::visit(
            [&](const auto &region) {
              using T = std::decay_t<decltype(region)>;
              if constexpr (!std::is_same_v<T, Dispatch>) {
                if (!region || !active.insert(region.get()).second)
                  throw std::invalid_argument("Invalid CUDA control topology");
                if constexpr (std::is_same_v<T,
                                             std::shared_ptr<const Parallel>>) {
                  for (const auto &branch : region->branches)
                    validate(branch);
                } else {
                  validate(region->condition);
                  if constexpr (std::is_same_v<T,
                                               std::shared_ptr<const Branch>>) {
                    for (const auto &body : region->bodies)
                      validate(body);
                  } else {
                    validate(region->body);
                  }
                }
                active.erase(region.get());
              }
            },
            step);
      }
    };
    validate(operations);
  }
  try {
    if (domain_)
      instance_ = domain_->prepare_owned_instance(
          state_, [&](const auto &) {
            state_->preparation_started = true;
            initialize(operations, domain_.get());
          });
    else if (parts) {
      parts->push_back(state_);
      state_->preparation_started = true;
      initialize(operations, allocation_domain);
    } else
      initialize(operations);
  } catch (const BackendRuntimeError &error) {
    if (state_->fault_domain)
      state_->fault_domain->report_backend_error(error, 0);
    throw;
  } catch (const GraphBuildError &error) {
    if (state_->fault_domain)
      state_->fault_domain->report_backend_error(
          BackendRuntimeError(Arch::cuda, error.code(), error.stage(),
                              error.what()),
          0);
    throw;
  }
}

std::unique_ptr<FixedGraph> FixedGraph::prepare_execution_instance(
    const std::vector<Operation> &operations,
    std::shared_ptr<RuntimeFaultDomain> owner,
    std::shared_ptr<ExecutionDomain> domain,
    std::shared_ptr<RuntimeCompletionResources> operands) {
  if (!domain)
    throw std::invalid_argument("CUDA execution instance requires a domain");
  return std::unique_ptr<FixedGraph>(
      new FixedGraph(operations, std::move(owner), {}, false, std::move(domain),
                     std::move(operands)));
}

std::unique_ptr<FixedGraph> FixedGraph::prepare_execution_part(
    const std::vector<Operation> &operations,
    std::shared_ptr<RuntimeFaultDomain> owner,
    std::shared_ptr<RuntimeCompletionResources> operands,
    std::vector<std::shared_ptr<RuntimeClient>> &parts,
    ExecutionDomain &allocation_domain) {
  return std::unique_ptr<FixedGraph>(
      new FixedGraph(operations, std::move(owner), {}, false, {},
                     std::move(operands), &parts, &allocation_domain));
}

void FixedGraph::enqueue_execution_part(void *stream) {
  if (!state_->independent || domain_ || !stream || state_->retired.load())
    throw std::logic_error(
        "CUDA execution part requires its live enclosing domain");
  CUDAContext::get_instance().launch_graph(state_->executable, stream);
}

void FixedGraph::snapshot_parameters(
    const std::vector<SubmissionParameterValue> &values) {
  if (state_->parameter_count > values.size())
    throw std::invalid_argument("Missing submission parameter values");
  if (state_->parameter_count)
    std::memcpy(state_->parameter_staging, values.data(),
                state_->parameter_count * sizeof(SubmissionParameterValue));
}

std::size_t FixedGraph::parameter_count() const {
  return state_->parameter_count;
}

void FixedGraph::enqueue_parameter_upload(void *stream) {
  auto &driver = CUDADriver::get_instance();
  for (const auto &upload : state_->parameter_uploads) {
    void *destination =
        static_cast<char *>(state_->arguments) + upload.destination;
    void *source =
        static_cast<char *>(state_->parameter_staging) + upload.source;
    std::uint64_t words = upload.bytes / sizeof(std::uint32_t);
    void *args[] = {&destination, &source, &words};
    driver.launch_kernel(state_->parameter_upload_function, 1, 1, 1, 32, 1, 1,
                         0, stream, args, nullptr);
  }
}

void FixedGraph::validate_retained_provider() const {
  if (!state_->native_only || state_->binding_frame || domain_ ||
      state_->submitted.load() || state_->retired.load() ||
      state_->retained_claimed.load())
    throw std::invalid_argument(
        "CUDA retained provider requires a fresh native-only recording");
}

void FixedGraph::adopt_retained_provider(
    const std::shared_ptr<RuntimeFaultDomain> &owner,
    std::vector<std::shared_ptr<RuntimeClient>> &parts) {
  std::lock_guard<std::mutex> lock(state_->retirement_mutex);
  validate_retained_provider();
  if (!owner || (state_->fault_domain && state_->fault_domain != owner))
    throw std::invalid_argument("CUDA provider belongs to another runtime");
  parts.push_back(state_);
  state_->retained_claimed = true;
  state_->fault_domain = owner;
  state_->independent = true;
  state_->preparation_started = true;
  state_->instance_identity =
      next_instance_identity.fetch_add(1, std::memory_order_relaxed);
  // Upload once during preparation. A failed upload leaves the entire state
  // registered for retirement; replay never allocates or uploads this graph.
  auto guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  driver.stream_create(&state_->stream, 1);
  driver.graph_upload(state_->executable, state_->stream);
  const auto result = driver.stream_synchronize.call_concurrent(state_->stream);
  if (result != CUDA_SUCCESS)
    throw BackendRuntimeError(Arch::cuda, result, "upload provider recording",
                              "CUDA provider preparation failed");
  driver.stream_destroy(state_->stream);
  state_->stream = nullptr;
}

void FixedGraph::enqueue_retained_provider(void *stream) {
  if (!state_->native_only)
    throw std::logic_error("CUDA provider recording contains kernel packets");
  enqueue_execution_part(stream);
}

std::shared_ptr<FixedGraph> FixedGraph::capture_binding_frame(
    const std::vector<Operation> &operations,
    std::shared_ptr<void> operands,
    std::shared_ptr<RuntimeFaultDomain> fault_domain) {
  if (!operands)
    throw std::invalid_argument(
        "CUDA binding frame requires operand ownership");
  return std::shared_ptr<FixedGraph>(new FixedGraph(
      operations, std::move(fault_domain), std::move(operands), true));
}

void *FixedGraph::binding_source() const {
  if (!state_->binding_frame || !state_->graph)
    throw std::invalid_argument("CUDA graph is not a captured binding frame");
  return state_->graph;
}

void FixedGraph::initialize(const std::vector<Operation> &operations,
                            ExecutionDomain *allocation_domain) {
  TI_ERROR_IF(operations.empty() || !available(),
              "Fixed CUDA Graph requires operations and driver graph support");
  auto &cuda = CUDAContext::get_instance();
  auto guard = cuda.get_guard();
  auto lock = cuda.get_submission_lock_guard();
  auto &driver = CUDADriver::get_instance();
  auto &state = *state_;
  state.native_only = std::all_of(
      operations.begin(), operations.end(), [](const auto &operation) {
        const auto *dispatch = std::get_if<Dispatch>(&operation);
        return dispatch && dispatch->external && !dispatch->bounded_extent &&
               !dispatch->adaptive_block_dim && dispatch->device_range_tasks.empty();
      });
  if (state.binding_frame) {
    if (!driver.graph_node_get_type.available() ||
        !driver.graph_exec_update_v1.available())
      throw std::invalid_argument("CUDA binding-frame updates are unavailable");
    for (const auto &operation : operations) {
      const auto *dispatch = std::get_if<Dispatch>(&operation);
      if (!dispatch || dispatch->bounded_extent || dispatch->adaptive_block_dim ||
          !dispatch->device_range_tasks.empty())
        throw std::invalid_argument(
            "CUDA binding frames require a flat fixed dispatch topology");
    }
  }
  std::vector<const Dispatch *> dispatches;
  std::unordered_map<const Dispatch *, std::size_t> dispatch_index;
  std::unordered_map<const While *, std::size_t> loop_index;
  std::unordered_map<const Branch *, std::size_t> branch_index;
  std::unordered_map<const Parallel *, std::size_t> parallel_index;
  std::vector<const Parallel *> parallel_regions;
  std::unordered_map<const Dispatch *, std::size_t> parallel_dispatches;
  std::size_t temporary_regions = 1;
  // Each occurrence owns its control storage, even for a reused descriptor.
  // Masked packets contain gate addresses and cannot share across occurrences.
  std::unordered_map<const Operation *, std::size_t> selected_index;
  std::vector<const While *> selected_regions;
  struct SelectedBuild {
    NestedPredicateGraphLayout layout;
    std::vector<std::size_t> packets;
  };
  std::vector<SelectedBuild> selected_builds;
  std::unordered_map<const Operation *, std::size_t> masked_branch_index;
  std::vector<const Branch *> masked_branches;
  struct MaskedBranchBuild {
    MaskedBranchGraphLayout layout;
    std::vector<std::size_t> packets;
  };
  std::vector<MaskedBranchBuild> masked_branch_builds;
  const auto flat_kernels = [](const auto &region) {
    return std::all_of(region.begin(), region.end(), [](const auto &op) {
      const auto *dispatch = std::get_if<Dispatch>(&op);
      return dispatch && !dispatch->external && !dispatch->bounded_extent &&
             !dispatch->adaptive_block_dim && dispatch->device_range_tasks.empty();
    });
  };
  std::unordered_set<const void *> active_controls;
  std::vector<CudaGraphConditionalControl64> controls;
  std::vector<CudaGraphConditionalControl> branch_controls;
  std::function<void(const std::vector<Operation> &)> collect;
  collect = [&](const std::vector<Operation> &sequence) {
    for (const auto &operation : sequence) {
      if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
        if (dispatch_index.emplace(dispatch, dispatches.size()).second)
          dispatches.push_back(dispatch);
      } else if (const auto *value =
                     std::get_if<std::shared_ptr<const Branch>>(&operation)) {
        const auto &branch = *value;
        if (!branch || !branch->selector)
          throw std::invalid_argument("Fixed CUDA branch requires a selector");
        branch->selection.validate(branch->bodies.size());
        if (branch->bodies.size() > std::numeric_limits<std::uint32_t>::max())
          throw std::invalid_argument("CUDA branch count exceeds its node ABI");
        if (branch->mode == BranchExecutionMode::cuda_masked) {
          if (!active_controls.empty() || !flat_kernels(branch->condition) ||
              !std::all_of(branch->bodies.begin(), branch->bodies.end(),
                           flat_kernels))
            throw std::invalid_argument(
                "Selected CUDA masked branch requires flat kernel regions");
          masked_branch_index.emplace(&operation, masked_branches.size());
          masked_branches.push_back(branch.get());
          collect(branch->condition);
          continue;
        }
        if (branch->mode != BranchExecutionMode::native)
          throw std::invalid_argument("Unsupported fixed CUDA branch mode");
        if (active_controls.count(branch.get()))
          throw std::invalid_argument(
              "Fixed CUDA control regions contain a cycle");
        if (!branch_index.emplace(branch.get(), branch_controls.size()).second)
          continue;
        active_controls.insert(branch.get());
        CudaGraphConditionalControl control;
        control.predicate = reinterpret_cast<std::uintptr_t>(branch->selector);
        control.iteration =
            branch->selection.kind == BranchSelection::Kind::nonzero ? 0 : 2;
        control.max_iterations = branch->bodies.size();
        control.continue_while_nonzero = branch->selection.has_default
                                             ? branch->bodies.size() - 1
                                             : ~std::uint32_t{0};
        branch_controls.push_back(control);
        collect(branch->condition);
        for (const auto &body : branch->bodies)
          collect(body);
        active_controls.erase(branch.get());
      } else if (const auto *value =
                     std::get_if<std::shared_ptr<const Parallel>>(&operation)) {
        const auto &parallel = *value;
        if (!parallel || parallel->branches.size() < 2 ||
            !active_controls.empty())
          throw std::invalid_argument(
              "Fixed CUDA parallel requires a flat region and at least two "
              "branches");
        if (!parallel_index.emplace(parallel.get(), parallel_regions.size())
                 .second)
          continue;
        parallel_regions.push_back(parallel.get());
        std::size_t branch_index = 0;
        for (const auto &branch : parallel->branches) {
          // Branch joins end every parallel temporary lifetime. Region zero
          // can therefore serve sequential work and the first branch; later
          // serial parallel regions reuse the same bounded arena.
          temporary_regions = std::max(temporary_regions, branch_index + 1);
          if (branch.empty())
            throw std::invalid_argument(
                "Fixed CUDA parallel requires nonempty branches");
          for (const auto &item : branch) {
            const auto *dispatch = std::get_if<Dispatch>(&item);
            if (!dispatch || dispatch->bounded_extent ||
                dispatch->adaptive_block_dim)
              throw std::invalid_argument(
                  "Fixed CUDA parallel requires ordinary dispatch branches");
            parallel_dispatches.emplace(dispatch, branch_index);
          }
          collect(branch);
          ++branch_index;
        }
      } else {
        const auto &loop = std::get<std::shared_ptr<const While>>(operation);
        if (!loop || !loop->predicate || loop->body.empty())
          throw std::invalid_argument(
              "Fixed CUDA while requires a predicate and nonempty body");
        if (loop->recipe) {
          if (!active_controls.empty() || !flat_kernels(loop->condition) ||
              !flat_kernels(loop->body))
            throw std::invalid_argument(
                "Selected CUDA control requires flat kernel "
                "regions");
          loop->recipe->validate(
              loop->condition.size(), loop->condition.size() + loop->body.size(),
              loop->continue_while_nonzero);
          for (const auto &inner : loop->recipe->inners)
            if (!inner.predicate)
              throw std::invalid_argument("Missing CUDA nested predicate");
          selected_index.emplace(&operation, selected_regions.size());
          selected_regions.push_back(loop.get());
          collect(loop->condition);
          if (loop->recipe->encoding == CudaControlEncoding::device_update)
            collect(loop->body);
          continue;
        }
        if (active_controls.count(loop.get()))
          throw std::invalid_argument(
              "Fixed CUDA control regions contain a cycle");
        if (!loop_index.emplace(loop.get(), controls.size()).second)
          continue;
        active_controls.insert(loop.get());
        CudaGraphConditionalControl64 control;
        control.predicate = reinterpret_cast<std::uintptr_t>(loop->predicate);
        control.max_iterations = loop->max_iterations;
        control.continue_while_nonzero = loop->continue_while_nonzero;
        controls.push_back(control);
        collect(loop->condition);
        collect(loop->body);
        active_controls.erase(loop.get());
      }
    }
  };
  collect(operations);
  const bool range_selected = std::any_of(
      dispatches.begin(), dispatches.end(),
      [](const auto *d) { return !d->device_range_tasks.empty(); });
  if (range_selected &&
      (state.binding_frame ||
       !branch_controls.empty() || !masked_branches.empty() ||
       !parallel_regions.empty() || !selected_regions.empty() ||
       std::any_of(dispatches.begin(), dispatches.end(), [](const auto *d) {
         return d->bounded_extent || d->adaptive_block_dim ||
                (d->external && !d->device_range_tasks.empty());
       })))
    throw std::invalid_argument(
        "CUDA device range requires ordinary dispatches or native while regions");
  const auto gated_begin = dispatches.size();
  struct GateBinding {
    void *pointer;
    std::uint32_t expected;
  };
  std::vector<GateBinding> packet_gates;
  bool has_device_update = false;
  for (const auto *loop : selected_regions) {
    const auto &recipe = *loop->recipe;
    const bool masked = recipe.encoding == CudaControlEncoding::masked;
    if (!masked &&
        (!driver.launch_kernel_ex.available() || !driver.graph_upload.available()))
      throw std::invalid_argument(
          "Selected CUDA device-update graph support is unavailable");
    if (recipe.inners.size() >=
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t))
      throw std::invalid_argument("CUDA nested gate storage size overflow");
    state.selected_controls.push_back(std::make_unique<State::SelectedControl>());
    auto &region = *state.selected_controls.back();
    region.masked = masked;
    region.gate_bytes = (recipe.inners.size() + 1) * sizeof(std::uint32_t);
    driver.malloc(reinterpret_cast<void **>(&region.gates), region.gate_bytes);
    selected_builds.emplace_back();
    auto &build = selected_builds.back();
    auto &layout = build.layout;
    layout.predicate = reinterpret_cast<std::uintptr_t>(loop->predicate);
    layout.gate = reinterpret_cast<std::uintptr_t>(region.gates);
    layout.iterations = loop->max_iterations;
    layout.initial_dispatches = loop->condition.size();
    layout.dispatches = layout.initial_dispatches + loop->body.size();
    for (std::size_t i = 0; i < recipe.inners.size(); ++i) {
      const auto &inner = recipe.inners[i];
      layout.inners.push_back(
          {reinterpret_cast<std::uintptr_t>(inner.predicate),
           reinterpret_cast<std::uintptr_t>(region.gates + i + 1),
           inner.max_iterations, inner.condition_begin, inner.body_begin,
           inner.end});
    }
    build.packets.reserve(layout.dispatches);
    for (const auto &item : loop->condition)
      build.packets.push_back(dispatch_index.at(&std::get<Dispatch>(item)));
    std::size_t child = 0;
    for (std::size_t i = 0; i < loop->body.size(); ++i) {
      const auto *dispatch = &std::get<Dispatch>(loop->body[i]);
      if (!masked) {
        build.packets.push_back(dispatch_index.at(dispatch));
        continue;
      }
      const auto index = layout.initial_dispatches + i;
      while (child < layout.inners.size() && index >= layout.inners[child].end)
        ++child;
      const auto gate = child < layout.inners.size() &&
                                index >= layout.inners[child].body_begin
                            ? layout.inners[child].gate
                            : layout.gate;
      build.packets.push_back(dispatches.size());
      dispatches.push_back(dispatch);
      packet_gates.push_back({reinterpret_cast<void *>(gate), 1u});
    }
    if (masked) {
      driver_graph_prepare_mask_latch();
    } else {
      has_device_update = true;
      const auto error = region.controls.initialize(std::move(layout), false);
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error,
                                  "prepare nested CUDA controls",
                                  "Selected device-update controls are unavailable");
    }
  }
  for (const auto *branch : masked_branches) {
    masked_branch_builds.emplace_back();
    auto &build = masked_branch_builds.back();
    auto &layout = build.layout;
    layout.predicate = reinterpret_cast<std::uintptr_t>(branch->selector);
    layout.conditional_type =
        branch->selection.kind == BranchSelection::Kind::nonzero ? 0 : 2;
    layout.branch_count = static_cast<std::uint32_t>(branch->bodies.size());
    layout.default_branch = branch->selection.has_default
                                ? layout.branch_count - 1
                                : ~std::uint32_t{0};
    for (const auto &body : branch->bodies) {
      if (body.size() > std::numeric_limits<std::size_t>::max() - layout.dispatches)
        throw std::invalid_argument("CUDA masked branch dispatch count overflow");
      layout.dispatches += body.size();
    }
    // An all-empty branch still executes its condition, but needs no latch,
    // device gate, or packets. Preserve empty cases in nonempty layouts.
    if (!layout.dispatches)
      continue;
    state.selected_controls.push_back(std::make_unique<State::SelectedControl>());
    auto &region = *state.selected_controls.back();
    region.masked = true;
    region.gate_bytes = sizeof(std::uint32_t);
    driver.malloc(reinterpret_cast<void **>(&region.gates), region.gate_bytes);
    layout.gate = reinterpret_cast<std::uintptr_t>(region.gates);
    build.packets.reserve(layout.dispatches);
    for (std::size_t i = 0; i < branch->bodies.size(); ++i) {
      for (const auto &item : branch->bodies[i]) {
        build.packets.push_back(dispatches.size());
        dispatches.push_back(&std::get<Dispatch>(item));
        packet_gates.push_back(
            {region.gates, static_cast<std::uint32_t>(i + 1)});
      }
    }
    driver_graph_prepare_mask_latch();
  }
  for (const auto *parallel : parallel_regions) {
    state.parallel.push_back(std::make_unique<ParallelGraphCapture>());
    state.parallel.back()->prepare(parallel->branches.size());
  }
  if (!controls.empty() || !branch_controls.empty()) {
    if (!conditional_control_available())
      throw std::invalid_argument(
          "Fixed CUDA control requires native conditional graph support");
    driver_graph_prepare_conditional_setter();
  }
  std::vector<std::pair<KernelLauncher *, KernelLaunchHandle>>
      sparse_dispatches;
  for (const auto *dispatch : dispatches)
    if (!dispatch->external && !dispatch->runtime_view)
      sparse_dispatches.emplace_back(dispatch->launcher, dispatch->handle);
  state.sparse_access =
      KernelLauncher::prepare_sparse_graph_access(sparse_dispatches);
  // Reject an already borrowed tree before packet binding/capture. Replay
  // checks the same complete closure before the first command is submitted.
  state.sparse_access.submit([] {});
  std::vector<KernelLauncher::GraphLaunchPacket> packets(dispatches.size());
  std::vector<BoundedGraphDispatch> bounded;
  std::uint32_t grid_limit = 0;
  std::vector<std::size_t> offsets;
  auto &image = state.host_arguments;
  // A flat unroll often repeats the exact same immutable arguments.
  // Reuse only the preceding byte image, never its launch or context.
  // Frames, mutable parameter slots and selected controls stay separate.
  const bool flat_fixed =
      !state.binding_frame && !state.independent && !range_selected &&
      controls.empty() && branch_controls.empty() && selected_regions.empty() &&
      masked_branches.empty() && parallel_regions.empty();
  const Dispatch *previous_fixed = nullptr;
  constexpr std::size_t alignment = 16;  // RuntimeContext argument ABI.
  if (state.independent && std::any_of(dispatches.begin(), dispatches.end(),
                                       [](const auto *dispatch) {
                                         return !dispatch->external &&
                                                !dispatch->runtime_view;
                                       })) {
    if (temporary_regions >
        std::numeric_limits<std::size_t>::max() / taichi_global_tmp_buffer_size)
      throw std::invalid_argument(
          "CUDA execution temporary storage size overflow");
    state.temporary_bytes = temporary_regions * taichi_global_tmp_buffer_size;
    driver.malloc(&state.temporaries, state.temporary_bytes);
    state.temporary_storage_identity =
        reinterpret_cast<std::uintptr_t>(state.temporaries);
  }
  for (std::size_t i = 0; i < dispatches.size(); ++i) {
    const auto &dispatch = *dispatches[i];
    if (dispatch.external) {
      previous_fixed = nullptr;
      offsets.push_back(0);
      continue;
    }
    const auto gate =
        i >= gated_begin ? packet_gates[i - gated_begin] : GateBinding{nullptr, 0};
    packets[i].runtime_view = dispatch.runtime_view.get();
    TI_ERROR_IF(
        !dispatch.launcher || !dispatch.context ||
            !(gate.pointer
                  ? dispatch.launcher->prepare_cuda_graph_gated_packet(
                        dispatch.handle, *dispatch.context, packets[i],
                        gate.pointer, gate.expected, true)
              : dispatch.bounded_extent
                  ? dispatch.launcher->prepare_cuda_graph_bounded_packet(
                        dispatch.handle, *dispatch.context, packets[i],
                        dispatch.bounded_extent, dispatch.bounded_capacity, true)
                  : dispatch.launcher->prepare_cuda_graph_launch_packet(
                        dispatch.handle, *dispatch.context, packets[i], true)),
        "Unsupported fixed CUDA Graph dispatch");
    auto &packet = packets[i];
    if (dispatch.runtime_view) {
      TI_ERROR_IF(
          !state.independent || parallel_dispatches.count(&dispatch),
          "CUDA sparse runtime views require an ordered independent region");
      dispatch.launcher->bind_sparse_runtime_view(packet,
                                                  *dispatch.runtime_view);
    } else if (state.independent) {
      const auto region = parallel_dispatches.find(&dispatch);
      const auto index =
          region == parallel_dispatches.end() ? 0 : region->second;
      dispatch.launcher->bind_execution_temporaries(
          packet,
          static_cast<char *>(state.temporaries) +
              index * taichi_global_tmp_buffer_size,
          taichi_global_tmp_buffer_size);
    } else if (!dispatch.device_range_tasks.empty()) {
      dispatch.launcher->bind_runtime_temporaries(packet);
    }
    if (packet.sparse_replay_lease) {
      TI_ERROR_IF(parallel_dispatches.count(&dispatch),
                  "Sparse fixed CUDA dispatch cannot enter a parallel branch");
      state.sparse_replay_leases.push_back(packet.sparse_replay_lease);
    }
    if (dispatch.adaptive_block_dim) {
      TI_ERROR_IF(!controls.empty() || !branch_controls.empty() ||
                      !selected_regions.empty() || !masked_branches.empty() ||
                      !packet.bounded_range ||
                      !dispatch.bounded_binding_identity ||
                      packet.offloaded_tasks.size() != 1 ||
                      packet.offloaded_tasks[0].block_dim !=
                          dispatch.adaptive_block_dim,
                  "Adaptive CUDA Graph requires a flat bounded kernel with "
                  "matching block dimension");
      const auto limit = dispatch.launcher->bounded_graph_grid_limit();
      TI_ERROR_IF(
          !limit || (grid_limit && grid_limit != limit),
          "Adaptive CUDA Graph requires a consistent consumer grid limit");
      grid_limit = limit;
      if (bounded.empty())
        bounded.resize(dispatches.size());
      auto &entry = bounded[i];
      entry.extent = reinterpret_cast<std::uintptr_t>(dispatch.bounded_extent);
      entry.capacity = dispatch.bounded_capacity;
      entry.block_dim = dispatch.adaptive_block_dim;
      entry.adaptive = true;
      if (i && dispatch.grouped_update) {
        const auto &previous = *dispatches[i - 1];
        entry.join_previous =
            previous.grouped_update &&
            previous.adaptive_block_dim == dispatch.adaptive_block_dim &&
            previous.bounded_capacity == dispatch.bounded_capacity &&
            previous.bounded_binding_identity ==
                dispatch.bounded_binding_identity;
      }
    }
    TI_ERROR_IF(
        !packet.bounded_range &&
            std::any_of(packet.offloaded_tasks.begin(),
                        packet.offloaded_tasks.end(),
                        [](const auto &task) { return task.one_to_one; }),
        "CUDA exact kernel requires its bounded launch recipe");
    if (flat_fixed && dispatch.parameters.empty() && !dispatch.bounded_extent &&
        !dispatch.adaptive_block_dim && !dispatch.runtime_view &&
        !packet.sparse_replay_lease && !packet.arg_buffer_prefix_size &&
        packet.arg_buffer_size &&
        packet.arg_buffer_size == packet.device_arg_buffer_size) {
      if (previous_fixed && previous_fixed->launcher == dispatch.launcher &&
          previous_fixed->handle.get_launch_id() == dispatch.handle.get_launch_id() &&
          packets[i - 1].arg_buffer_size == packet.arg_buffer_size &&
          std::memcmp(image.data() + offsets.back(), packet.context.arg_buffer,
                      packet.arg_buffer_size) == 0) {
        offsets.push_back(offsets.back());
        continue;
      }
      previous_fixed = &dispatch;
    } else {
      previous_fixed = nullptr;
    }
    TI_ERROR_IF(
        image.size() > std::numeric_limits<std::size_t>::max() - alignment,
        "Fixed CUDA argument image overflows address space");
    const auto offset = (image.size() + alignment - 1) & ~(alignment - 1);
    offsets.push_back(offset);
    TI_ERROR_IF(packet.device_arg_buffer_size >
                    std::numeric_limits<std::size_t>::max() - offset,
                "Fixed CUDA argument image overflows address space");
    if (packet.device_arg_buffer_size) {
      image.resize(offset + packet.device_arg_buffer_size);
      if (!packet.argument_prefix.empty())
        std::memcpy(image.data() + offset, packet.argument_prefix.data(),
                    packet.argument_prefix.size());
      if (packet.arg_buffer_size)
        std::memcpy(image.data() + offset + packet.arg_buffer_prefix_size,
                    packet.context.arg_buffer, packet.arg_buffer_size);
    }
    for (const auto &patch : dispatch.parameters) {
      const auto width = patch.bytes;
      constexpr auto slot_width = sizeof(SubmissionParameterValue);
      if (state.binding_frame || domain_ || (width != 4 && width != 8) ||
          patch.argument_offset % 4 ||
          patch.argument_offset > packet.arg_buffer_size ||
          width > packet.arg_buffer_size - patch.argument_offset ||
          patch.slot >= std::numeric_limits<std::size_t>::max() / slot_width)
        throw std::invalid_argument("Invalid submission parameter");
      state.parameter_count = std::max(state.parameter_count, patch.slot + 1);
      State::ParameterUpload upload{
          patch.slot * slot_width,
          offset + packet.arg_buffer_prefix_size + patch.argument_offset,
          width};
      if (!state.parameter_uploads.empty() &&
          state.parameter_uploads.back().source +
                  state.parameter_uploads.back().bytes ==
              upload.source &&
          state.parameter_uploads.back().destination +
                  state.parameter_uploads.back().bytes ==
              upload.destination) {
        state.parameter_uploads.back().bytes += width;
      } else {
        state.parameter_uploads.push_back(upload);
      }
    }
  }
  if (state.parameter_count) {
    int unified = 0;
    driver.device_get_attribute(&unified,
                                CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
                                CUDAContext::get_instance().get_device());
    if (!unified)
      throw std::invalid_argument(
          "Submission parameters require CUDA unified addressing");
    state.parameter_upload_function = driver_graph_prepare_parameter_upload();
    // Non-write-combined cuMemHostAlloc storage has the same host/device
    // address with UVA. GPU copies avoid a blocked peer's DMA queue head.
    if (allocation_domain) {
      state.parameter_storage = allocation_domain->acquire_parameter_storage(
          state.parameter_count * sizeof(SubmissionParameterValue));
      state.parameter_staging = state.parameter_storage.get();
    } else {
      // One ordinary prepared frame owns this pinned snapshot. Its caller
      // must retain the previous queue completion before allowing an update.
      driver.mem_host_alloc(&state.parameter_staging,
                            state.parameter_count * sizeof(SubmissionParameterValue), 0);
    }
  }
  if (grid_limit) {
    std::uint32_t error = CUDA_SUCCESS;
    if (!state.bounded.initialize(bounded, grid_limit, false, &error))
      throw BackendRuntimeError(Arch::cuda, error,
                                "prepare adaptive CUDA controls",
                                "Selected adaptive CUDA graph is unavailable");
  }
  if (range_selected) {
    std::vector<std::size_t> recording_counts(dispatches.size());
    std::function<void(const std::vector<Operation> &)> count_recordings;
    count_recordings = [&](const std::vector<Operation> &sequence) {
      for (const auto &operation : sequence) {
        if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          auto &count = recording_counts[dispatch_index.at(dispatch)];
          if (count == std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("CUDA range recording count overflow");
          ++count;
        } else {
          const auto &loop = *std::get<std::shared_ptr<const While>>(operation);
          count_recordings(loop.condition);
          count_recordings(loop.body);
          count_recordings(loop.condition);
        }
      }
    };
    count_recordings(operations);
    std::vector<std::vector<std::size_t>> selections;
    selections.reserve(dispatches.size());
    for (const auto *dispatch : dispatches)
      selections.push_back(dispatch->device_range_tasks);
    std::uint32_t error = CUDA_SUCCESS;
    if (!state.range.initialize(packets, selections, taichi_global_tmp_buffer_size,
                                &error, recording_counts))
      throw BackendRuntimeError(Arch::cuda, error, "prepare CUDA range controls",
                                "Selected CUDA range control is unavailable");
  }
  state.bytes = image.size();
  driver.stream_create(&state.stream, CU_STREAM_NON_BLOCKING);
  if (state.bytes) {
    driver.malloc(&state.arguments, state.bytes);
    driver.memcpy_host_to_device_async(state.arguments, image.data(),
                                       image.size(), state.stream);
    // Only argument preparation submits here, never user mathematical work.
    driver.stream_synchronize(state.stream);
  }
  std::vector<std::uint8_t>().swap(state.host_arguments);
  for (std::size_t i = 0; i < packets.size(); ++i) {
    if (packets[i].device_arg_buffer_size) {
      packets[i].device_arg_buffer =
          static_cast<char *>(state.arguments) + offsets[i];
      packets[i].context.arg_buffer =
          static_cast<char *>(packets[i].device_arg_buffer) +
          packets[i].arg_buffer_prefix_size;
    }
  }
  auto record_dispatch_index = [&](std::size_t index, void *stream) {
    const auto &dispatch = *dispatches[index];
    if (dispatch.external) {
      const auto retain = [&] {
        if (dispatch.take_resources) {
          if (auto resource = dispatch.take_resources())
            state.capture_resources.push_back(std::move(resource));
        }
      };
      try {
        dispatch.external(stream);
      } catch (...) {
        retain();
        throw;
      }
      retain();
    } else {
      if (range_selected) {
        const auto error = state.range.capture(index, *dispatch.launcher,
                                                packets[index], stream);
        if (error != CUDA_SUCCESS)
          throw BackendRuntimeError(Arch::cuda, error, "capture CUDA range task",
                                    "Selected CUDA range task capture failed");
      } else if (grid_limit) {
        const auto error = state.bounded.capture(index, *dispatch.launcher,
                                                 packets[index], stream);
        if (error != CUDA_SUCCESS)
          throw BackendRuntimeError(
              Arch::cuda, error, "capture adaptive CUDA kernel",
              "Selected adaptive CUDA kernel capture failed");
      } else {
        dispatch.launcher->capture_cuda_graph_launch(packets[index], stream);
      }
    }
  };
  const auto record_dispatch = [&](const Dispatch &dispatch, void *stream) {
    record_dispatch_index(dispatch_index.at(&dispatch), stream);
  };
  const auto record_operation = [&](const Operation &operation, void *stream) {
    if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
      record_dispatch(*dispatch, stream);
      return;
    }
    if (const auto *value =
            std::get_if<std::shared_ptr<const Branch>>(&operation)) {
      const auto &build =
          masked_branch_builds[masked_branch_index.at(&operation)];
      for (const auto &item : (*value)->condition)
        record_dispatch(std::get<Dispatch>(item), stream);
      if (!build.packets.empty())
        capture_masked_branch_graph(
            build.layout, stream, [&](std::size_t index) {
              record_dispatch_index(build.packets[index], stream);
            });
      return;
    }
    if (const auto *value =
            std::get_if<std::shared_ptr<const While>>(&operation)) {
      const auto index = selected_index.at(&operation);
      auto &region = *state.selected_controls[index];
      const auto &build = selected_builds[index];
      if (region.masked) {
        capture_masked_while_graph(
            build.layout, (*value)->continue_while_nonzero, stream,
            [&](std::size_t dispatch) {
              record_dispatch_index(build.packets[dispatch], stream);
            });
        return;
      }
      const auto error = region.controls.capture(
          stream, [&](std::size_t index, std::vector<void *> *nodes) {
            const auto packet_index = build.packets[index];
            const auto &dispatch = *dispatches[packet_index];
            if (!nodes) {
              record_dispatch_index(packet_index, stream);
              return static_cast<std::uint32_t>(CUDA_SUCCESS);
            }
            std::uint32_t result = CUDA_SUCCESS;
            if (!dispatch.launcher->capture_cuda_graph_updatable_launch(
                    packets[packet_index], stream, nodes,
                    &result))
              return result == CUDA_SUCCESS
                         ? static_cast<std::uint32_t>(CUDA_ERROR_NOT_SUPPORTED)
                         : result;
            return result;
          });
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error,
                                  "capture nested CUDA payload",
                                  "Selected device-update capture failed");
      return;
    }
    const auto &parallel =
        *std::get<std::shared_ptr<const Parallel>>(operation);
    const auto error = state.parallel[parallel_index.at(&parallel)]->capture(
        stream, [&](std::size_t index, void *branch_stream) {
          for (const auto &item : parallel.branches[index])
            record_dispatch(std::get<Dispatch>(item), branch_stream);
          return CUDA_SUCCESS;
        });
    if (error != CUDA_SUCCESS)
      throw BackendRuntimeError(Arch::cuda, error,
                                "capture fixed CUDA parallel",
                                "CUDA branch capture failed");
  };
  if (controls.empty() && branch_controls.empty()) {
    auto capture_lock = cuda.get_graph_capture_lock_guard();
    driver.stream_begin_capture(state.stream,
                                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    state.capturing = true;
    for (const auto &operation : operations)
      record_operation(operation, state.stream);
    const auto error =
        driver.stream_end_capture.call(state.stream, &state.graph);
    state.capturing = false;
    if (error != CUDA_SUCCESS)
      throw BackendRuntimeError(
          Arch::cuda, error, "end fixed CUDA capture",
          driver.stream_end_capture.get_error_message(error));
  } else {
    if (controls.size() >
        std::numeric_limits<std::size_t>::max() / sizeof(controls[0]))
      throw std::invalid_argument("Fixed CUDA control storage overflow");
    const auto loop_bytes = controls.size() * sizeof(controls[0]);
    if (branch_controls.size() >
        (std::numeric_limits<std::size_t>::max() - loop_bytes) /
            sizeof(branch_controls[0]))
      throw std::invalid_argument("Fixed CUDA branch storage overflow");
    state.control_bytes =
        loop_bytes + branch_controls.size() * sizeof(branch_controls[0]);
    driver.malloc(reinterpret_cast<void **>(&state.controls),
                  state.control_bytes);
    auto *branch_storage = reinterpret_cast<CudaGraphConditionalControl *>(
        reinterpret_cast<std::uint8_t *>(state.controls) + loop_bytes);
    if (loop_bytes)
      driver.memcpy_host_to_device_async(state.controls, controls.data(),
                                         loop_bytes, state.stream);
    if (!branch_controls.empty())
      driver.memcpy_host_to_device_async(branch_storage, branch_controls.data(),
                                         state.control_bytes - loop_bytes,
                                         state.stream);
    driver.stream_synchronize(state.stream);
    driver.graph_create(&state.graph, 0);
    GraphRegionBuilder builder(state.graph, state.stream);
    using Dependencies = GraphRegionBuilder::Dependencies;
    std::function<Dependencies(CUgraph, Dependencies,
                               const std::vector<Operation> &)>
        record;
    record = [&](CUgraph graph, Dependencies dependencies,
                 const std::vector<Operation> &sequence) {
      std::size_t begin = 0;
      while (begin < sequence.size()) {
        auto end = begin;
        while (end < sequence.size() &&
               (!std::holds_alternative<std::shared_ptr<const Branch>>(
                    sequence[end]) ||
                std::get<std::shared_ptr<const Branch>>(sequence[end])->mode ==
                    BranchExecutionMode::cuda_masked) &&
               (!std::holds_alternative<std::shared_ptr<const While>>(
                    sequence[end]) ||
                std::get<std::shared_ptr<const While>>(sequence[end])
                    ->recipe))
          ++end;
        if (end != begin) {
          dependencies =
              builder.capture(graph, dependencies, [&](void *stream) {
                for (auto i = begin; i < end; ++i)
                  record_operation(sequence[i], stream);
              });
          begin = end;
          continue;
        }
        if (const auto *value =
                std::get_if<std::shared_ptr<const Branch>>(&sequence[begin])) {
          const auto &branch = **value;
          ++begin;
          auto *control = branch_storage + branch_index.at(&branch);
          const auto handle = builder.conditional_handle();
          dependencies =
              record(graph, std::move(dependencies), branch.condition);
          dependencies =
              builder.capture(graph, dependencies, [&](void *stream) {
                driver_graph_set_branch_conditional(control, handle, stream);
              });
          const auto node = builder.add_branch(
              graph, dependencies, handle,
              branch.selection.kind == BranchSelection::Kind::nonzero
                  ? GraphRegionBuilder::BranchKind::if_else
                  : GraphRegionBuilder::BranchKind::indexed,
              branch.bodies.size());
          for (std::size_t i = 0; i < node.bodies.size(); ++i) {
            record(node.bodies[i], {}, branch.bodies[i]);
            std::size_t count = 0;
            driver.graph_get_nodes(node.bodies[i], nullptr, &count);
            state.nodes += count;
          }
          dependencies = {node.node};
          continue;
        }
        const auto &loop =
            std::get<std::shared_ptr<const While>>(sequence[begin++]);
        auto *control = state.controls + loop_index.at(loop.get());
        const auto handle = builder.conditional_handle();
        dependencies = record(graph, std::move(dependencies), loop->condition);
        dependencies = builder.capture(graph, dependencies, [&](void *stream) {
          driver_graph_set_conditional64(control, handle, stream, true);
        });
        const auto node = builder.add_while(graph, dependencies, handle);
        auto tail = record(node.body, {}, loop->body);
        tail = record(node.body, std::move(tail), loop->condition);
        builder.capture(node.body, tail, [&](void *stream) {
          driver_graph_set_conditional64(control, handle, stream, false);
        });
        std::size_t count = 0;
        driver.graph_get_nodes(node.body, nullptr, &count);
        state.nodes += count;
        dependencies = {node.node};
      }
      return dependencies;
    };
    record(state.graph, {}, operations);
  }
  for (const auto &resource : state.capture_resources) {
    resource->finalize();
    const auto bytes = resource->requested_device_bytes();
    if (bytes > std::numeric_limits<std::size_t>::max() - state.capture_bytes)
      throw std::invalid_argument("Fixed CUDA capture storage size overflow");
    state.capture_bytes += bytes;
  }
  for (const auto &region : state.selected_controls) {
    if (!region->masked) {
      const auto error = region->controls.finalize_nodes();
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error,
                                  "finalize nested CUDA nodes",
                                  "Selected device-update node table failed");
    }
    const auto bytes = region->controls.device_bytes();
    if (bytes > std::numeric_limits<std::size_t>::max() - state.control_bytes ||
        region->gate_bytes >
            std::numeric_limits<std::size_t>::max() - state.control_bytes - bytes)
      throw std::invalid_argument("CUDA nested control storage size overflow");
    state.control_bytes += bytes + region->gate_bytes;
  }
  if (!state.binding_frame)
    driver.graph_instantiate_with_flags(&state.executable, state.graph, 0);
  if (grid_limit || has_device_update || state.independent || range_selected) {
    driver.graph_upload(state.executable, state.stream);
    driver.stream_synchronize(state.stream);
    if (grid_limit) {
      const auto error = state.bounded.upload();
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error,
                                  "upload adaptive CUDA controls",
                                  "Selected adaptive CUDA control upload failed");
    }
    if (range_selected) {
      const auto error = state.range.upload();
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error, "upload CUDA range controls",
                                  "Selected CUDA range control upload failed");
    }
    for (const auto &region : state.selected_controls) {
      if (region->masked)
        continue;
      const auto error = region->controls.upload(false);
      if (error != CUDA_SUCCESS)
        throw BackendRuntimeError(Arch::cuda, error,
                                  "upload nested CUDA controls",
                                  "Selected device-update control upload failed");
    }
  }
  std::size_t root_nodes = 0;
  driver.graph_get_nodes(state.graph, nullptr, &root_nodes);
  state.nodes += root_nodes;
  if (state.binding_frame) {
    if (!root_nodes)
      throw std::invalid_argument("CUDA binding frame contains no commands");
    std::vector<void *> nodes(root_nodes);
    driver.graph_get_nodes(state.graph, nodes.data(), &root_nodes);
    for (auto *node : nodes) {
      std::uint32_t type = 0;
      driver.graph_node_get_type(node, &type);
      // Match the JIT frame contract: kernel, memcpy and memset only.
      if (type != 0 && type != 1 && type != 2)
        throw std::invalid_argument("Unsupported CUDA binding-frame node");
    }
  } else {
    driver.graph_destroy(state.graph);
    state.graph = nullptr;
  }
  // Keep this instance's nonblocking preparation stream for cold storage
  // retirement. Replay still uses only the selected execution domain.
  if (!state.independent) {
    driver.stream_destroy(state.stream);
    state.stream = nullptr;
  }
}

FixedGraph::~FixedGraph() = default;
RuntimeCompletion FixedGraph::submit(
    const std::vector<RuntimeCompletion> &dependencies) {
  if (!domain_)
    throw std::invalid_argument(
        "Fixed CUDA graph was not prepared for an execution domain");
  return domain_->submit_instance(
      instance_, dependencies, state_, [state = state_](void *stream) {
        CUDAContext::get_instance().launch_graph(state->executable, stream);
      });
}

void FixedGraph::retire_execution_instance() {
  if (!domain_)
    throw std::invalid_argument(
        "Fixed CUDA graph was not prepared for an execution domain");
  domain_->retire_instance(instance_);
}

FixedGraph::InstanceSnapshot FixedGraph::instance_snapshot() const {
  return {state_->instance_identity, state_->temporary_storage_identity,
          state_->temporary_bytes, state_->retired.load()};
}

void FixedGraph::run() {
  if (domain_) {
    (void)submit();
    return;
  }
  if (state_->independent)
    throw std::invalid_argument(
        "CUDA execution parts require enclosing submission");
  if (state_->binding_frame)
    throw std::invalid_argument(
        "Captured CUDA binding frames require a replay family");
  if (state_->fault_domain)
    state_->fault_domain->throw_if_submission_disallowed("launch CUDA graph");
  auto &cuda = CUDAContext::get_instance();
  auto guard = cuda.get_guard();
  auto lock = cuda.get_submission_lock_guard();
  try {
    state_->sparse_access.submit([&] {
      state_->submitted = true;
      enqueue_parameter_upload(nullptr);
      CUDAContext::get_instance().launch_graph(state_->executable, nullptr);
    });
  } catch (const BackendRuntimeError &error) {
    if (state_->fault_domain)
      state_->fault_domain->report_backend_error(error, 0);
    throw;
  }
}
std::size_t FixedGraph::argument_bytes() const {
  return state_->bytes;
}
std::size_t FixedGraph::control_bytes() const {
  return state_->control_bytes + state_->bounded.device_bytes() +
         state_->range.device_bytes() + state_->temporary_bytes;
}
std::size_t FixedGraph::capture_bytes() const {
  return state_->capture_bytes;
}
std::size_t FixedGraph::node_count() const {
  return state_->nodes;
}
}  // namespace taichi::lang::cuda
