Parameters controlling the **Fast Multipole Method (FMM)** evaluator.

These settings configure the [`ferreus_bbfmm`] backend, which performs
fast evaluation of RBF interpolants by hierarchically partitioning space
and approximating long-range interactions through low-rank interpolation
and optional M2L operator compression.

Defaults are provided by [`FmmParams::new_defaults`], which selects
appropriate values based on the chosen kernel type.

### Intended Usage
This configuration is primarily exposed for **developers and advanced users**
who wish to experiment with or tune FMM performance. In most cases, the
defaults provide an excellent balance between accuracy, memory usage, and
computation time across a broad range of problems.

The interpolation order is chosen to meet the requested accuracy, so a smaller
accuracy improves the approximation but also increases computational cost.
By default (`accuracy` is `None`) the order used for fitting is measured, not predicted:
the solver's first matrix-vector product is compared with direct sums at 300 sampled
points, and the order is the lowest expected to keep that error within the fitting
tolerance / 10. The order is then checked at that value and raised one step at a time
while each step at least halves the error. Evaluators use the higher of the fitted
order and the order for an accuracy of the fitting tolerance / 100. For an interpolator
made from coefficients, or a loaded model that was saved without an order, the order is
measured in the same way if the FMM will be used for evaluation. A model that was just
solved directly evaluates with that accuracy alone.
Both are in the units of the data values (a relative tolerance is
scaled by the root mean square of the data values). Setting `accuracy` chooses the
order from the kernel's interpolation error alone, for fitting and evaluation; an
accuracy that is too loose may stall solver convergence.

### Default Values
- `accuracy`: `None` (fitting order measured; evaluation uses at least that order)
- `max_points_per_cell`: [`SizePolicy::Auto`](crate::config::SizePolicy::Auto)
- `compression_type`: [`FmmCompressionType::ACA`]
- `eval_chunk_size`: `1024`

Maximum number of points per cell before it is subdivided.
For fitting, Auto uses max(256, the largest power of two <= interpolation_order^dimensions).
For evaluation, Auto uses 256. Fixed(n) uses the provided positive limit for both.

# Examples
```
use ferreus_rbf::{
    config::{
        FmmParams, 
        FmmCompressionType, SizePolicy
    }, 
    interpolant_config::RBFKernelType
};
///
// Create FMM parameters with defaults tuned for a Linear kernel
let fmm = FmmParams::new_defaults(RBFKernelType::Linear);
///
assert_eq!(fmm.compression_type, FmmCompressionType::ACA);
assert_eq!(fmm.max_points_per_cell, SizePolicy::Auto);
```
