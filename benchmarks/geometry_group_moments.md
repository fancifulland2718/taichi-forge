# What survives spatial grouping of point loads?

Run `python -m benchmarks.geometry_group_moments` and
`python -m pytest -q tests/python/geometry/test_geometry_group_moments.py`.
This NumPy example takes explicit integer group IDs and world coordinates.
It neither assigns bins nor changes a solver. Choose the window and its
boundary convention once. Filter the input before grouping. Keep each
source row and its group ID for the reference calculation. The output
lists occupied groups, including those with exactly zero resultant.

For a group with center $c$, let $r_i=x_i-c$. Compute in consistent units

$$
 F=\sum_i f_i,\qquad
 \tau=\sum_i r_i\times f_i,\qquad
 D=\sum_i f_i r_i^T.
$$

For any origin $o$, the moment is $(c-o)\times F+\tau$.
The skew matrix $D-D^T$ acts on a vector as $\tau\times v$. A rigid
virtual rotation needs only the resultant and couple. For the affine
virtual displacement $a+B r$, work is $F\cdot a + D:B$, with the
entrywise tensor contraction. Symmetric strain can see the part that a
couple discards. Casts of the resultant still affect a translated moment.

In one 0.75 mm bin, opposite unit y forces at x = ±0.25 mm give zero
resultant and 0.5 N mm about z. Opposite axial forces give zero resultant
and couple but 0.5 N mm under unit axial extension. Three axial forces
(+1,+1,−2) at (−0.25,+0.25,0) mm even give zero D, yet their work for
$u_x=x^2/(1\,\mathrm{mm})$ is 0.125 N mm. No summary here recovers unique
nodal forces.

For a force distributed by a material row, use the individual weighted
forces exactly once. Choose either the common published point or each
node at the same configuration as the application point. Use the original
group in both calculations. With unit-sum weights the difference between
these moments equals the offset from the weighted support to the published
point crossed with the full force. An offset along the normal couples only
to tangential force. A later configuration instead measures motion, and
renormalizing stored weights can hide a separate resultant discrepancy.

Keeping sparse rows is enough to recompute all these summaries if the
coordinates and IDs are retained. Store a couple when only rigid work is
needed or a first moment when a consumer specifically needs affine work.
A three-component force image alone cannot supply either missing quantity.