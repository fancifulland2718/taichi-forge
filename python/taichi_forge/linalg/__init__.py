"""Runtime-bound and sparse linear algebra support."""

from taichi_forge.linalg._decomposition import eig, polar_decompose, svd, sym_eig
from taichi_forge.linalg._device_cholesky import device_cholesky_factor, device_cholesky_solve
from taichi_forge.linalg._device_csr_batch_block import device_csr_batch_symmetric_block
from taichi_forge.linalg._device_csr_block import device_csr_symmetric_block
from taichi_forge.linalg._device_csr_box_least_squares import device_csr_box_least_squares
from taichi_forge.linalg._device_csr_box_qp import device_csr_box_qp
from taichi_forge.linalg._device_csr_least_squares import device_csr_least_squares
from taichi_forge.linalg._device_csr_min_norm import device_csr_min_norm
from taichi_forge.linalg._device_csr_matmul import device_csr_batch_matmul, device_csr_matmul
from taichi_forge.linalg._device_csr_multi_solve import device_csr_multi_solve
from taichi_forge.linalg._device_csr_product import device_csr_gram, device_csr_product
from taichi_forge.linalg._device_csr_matvec import (
    device_bsr_matvec,
    device_bsr_residual,
    device_bsr_transpose_matvec,
    device_csr_matvec,
    device_csr_residual,
    device_csr_transpose_matvec,
)
from taichi_forge.linalg._device_csr_transform import device_csr_add_diagonal, device_csr_diagonal, device_csr_scale
from taichi_forge.linalg._device_bsr_to_csr import device_bsr_to_csr
from taichi_forge.linalg._device_coo_pattern import device_coo_pattern, device_coo_update
from taichi_forge.linalg._device_coo_to_csr import device_coo_batch_to_csr, device_coo_to_csr, device_coo_to_bsr
from taichi_forge.linalg._device_csr_batch import device_csr_batch_matvec, device_csr_batch_solve
from taichi_forge.linalg._device_csr_batch_box_least_squares import device_csr_batch_box_least_squares
from taichi_forge.linalg._device_csr_batch_least_squares import device_csr_batch_least_squares
from taichi_forge.linalg._device_bsr_elements import device_bsr_batch_assemble, device_bsr_element_pattern
from taichi_forge.linalg._device_bsr_batch import (
    device_bsr_batch_dirichlet,
    device_bsr_batch_matvec,
    device_bsr_batch_solve,
    device_bsr_batch_update,
)
from taichi_forge.linalg._device_bsr_solve import device_bsr_solve
from taichi_forge.linalg._device_csr_solve import device_csr_solve
from taichi_forge.linalg._device_csr_system import device_csr_combine, device_csr_eliminate
from taichi_forge.linalg._device_eigh import device_eigh, device_modal_project
from taichi_forge.linalg._device_fft import device_fft, device_fft_aux_shape
from taichi_forge.linalg._device_laplacian_solve import device_laplacian_batch_solve, device_laplacian_solve
from taichi_forge.linalg._device_lu import device_lu_factor, device_lu_solve
from taichi_forge.linalg._device_matmul import device_matmul
from taichi_forge.linalg._device_qr import device_qr_apply, device_qr_factor, device_qr_solve
from taichi_forge.linalg._device_svd import device_svd_factor, device_svd_solve
from taichi_forge.linalg._dense_solve import solve
from taichi_forge.linalg import experimental
from taichi_forge.linalg import small as small
from taichi_forge.linalg._fft import record_fft
from taichi_forge.linalg._matmul import record_matmul
from taichi_forge.linalg._contraction import record_contraction
from taichi_forge.linalg._sparse_matmul import record_sparse_matmul
from taichi_forge.linalg._sparse_solve import record_sparse_solve
from taichi_forge.linalg._prepared_operator import PreparedOperatorPlan
from taichi_forge.linalg._runtime import (
    BatchedSolvePlan,
    BatchedSolveResult,
    BatchedSolveWorkspacePool,
    BatchedSubmissionTelemetry,
    LinearOperator,
    OperatorCapabilities,
    OperatorQualificationReport,
    OperatorTraits,
    PreconditionerPlan,
    PreconditionerSession,
    SmallBlockInverseBuilder,
    SmallBlockInverseResult,
    SolveGraphTerminal,
    SolveGraphTerminalPacket,
    SolveGraphTerminalSnapshot,
    SolvePlan,
    SolvePlanSubmission,
    SolveQualificationReport,
    SolveResult,
    SolveSubmission,
    VectorView,
    aslinearoperator,
    block_diagonal,
    identity,
    inverse_block_diagonal,
    qualify_operator,
    qualify_solve_plan,
    summarize_operator_qualifications,
    summarize_solve_qualifications,
    vector_io_capabilities,
    vector_view,
)
from taichi_forge.linalg.matrixfree_cg import (
    FieldLinearOperator,
    MatrixFreeBICGSTAB,
    MatrixFreeCG,
    prepare_matrix_free_bicgstab,
    prepare_matrix_free_cg,
)
from taichi_forge.linalg.sparse_bicgstab import SparseBiCGSTAB
from taichi_forge.linalg.sparse_cg import SparseCG
from taichi_forge.linalg.sparse_minres import SparseMINRES
from taichi_forge.linalg.sparse_matrix import *
from taichi_forge.linalg.sparse_solver import SparseSolver
