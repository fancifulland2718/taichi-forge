"""Compatibility imports for the solver execution APIs in ``taichi_forge.linalg``."""

from taichi_forge.linalg._runtime import (
    BatchedSolvePlan,
    BatchedSolveResult,
    BatchedSolveWorkspacePool,
    BatchedSubmissionTelemetry,
    PreconditionerPlan,
    PreconditionerSession,
    SolveGraphTerminal,
    SolveGraphTerminalPacket,
    SolveGraphTerminalSnapshot,
    SolvePlan,
    SolvePlanSubmission,
    SolveQualificationReport,
    SolveResult,
    SolveSubmission,
    qualify_solve_plan,
    summarize_solve_qualifications,
)

__all__ = [
    "BatchedSolvePlan",
    "BatchedSolveResult",
    "BatchedSolveWorkspacePool",
    "BatchedSubmissionTelemetry",
    "PreconditionerPlan",
    "PreconditionerSession",
    "SolveGraphTerminal",
    "SolveGraphTerminalPacket",
    "SolveGraphTerminalSnapshot",
    "SolvePlan",
    "SolvePlanSubmission",
    "SolveQualificationReport",
    "SolveResult",
    "SolveSubmission",
    "qualify_solve_plan",
    "summarize_solve_qualifications",
]
