"""Program capabilities, primitive views, reusable plans, diagnostics and workspace ownership."""

# These implementations used to share _algorithms.py. Keep all of them in
# the source identity used by primitive providers and native Graph recipes.
_PRIMITIVE_SOURCE_FILES = (
    "algorithms/_algorithms.py",
    "algorithms/_operations/_bucket.py",
    "algorithms/_operations/_checks.py",
    "algorithms/_operations/_compact.py",
    "algorithms/_operations/_differentiable.py",
    "algorithms/_operations/_grouped_reduce.py",
    "algorithms/_operations/_histogram.py",
    "algorithms/_operations/_indexed.py",
    "algorithms/_operations/_reduce.py",
    "algorithms/_operations/_scan_ad.py",
    "algorithms/_operations/_segmented.py",
    "algorithms/_operations/_sort.py",
    "algorithms/_operations/_transform.py",
    "algorithms/_operations/_unique.py",
    "algorithms/_planning/_diagnostics.py",
    "algorithms/_planning/_plans.py",
    "algorithms/_planning/_providers.py",
    "algorithms/_planning/_views.py",
    "algorithms/_planning/_workspaces.py",
)
