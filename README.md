# tridiag: Differentiable, High-Performance Tridiagonal Solvers

`tridiag` is a Python library for solving tridiagonal linear systems ($Ax = d$) across 1D and multidimensional batched arrays designed to maximize performance on Apple Silicon. 

 - Composable automatic differentiation in [MLX](https://github.com/ml-explore/mlx) including a fused custom Metal kernel with analytic implicit VJP and JVP for Apple Silicon
 - Multi-core Numba CPU solvers for `float64` and non-Apple-Silicon hardware.

Tridiagonal linear systems are commonly found in PDE solvers and inverse problems (learning spatially varying diffusivity or boundary conditions through Crank-Nicolson / ADI time steps), differentiable cubic splines, Gaussian processes, and implicit neural network layers. This library is designed to speed up research for practitioners using these systems on commodity hardware.

## Differentiable Solvers & Backpropagation (MLX / Metal)

Every GPU solver in `tridiag` (`thomas_metal`, `thomas_mlx`, `cr_mlx`, `pcr_mlx`) integrates directly with MLX's function transformations (`mx.grad`, `mx.value_and_grad`, and `mx.jvp`) and composes cleanly across multiple solves, neural network layers, and multidimensional `axis` sweeps.

### Implicit Differentiation in Metal (`thomas_metal`)
Instead of naively differentiating through the Thomas algorithm, `thomas_metal` implements custom VJP and JVP rules via implicit differentiation of $Ax = d$:

- **Reverse mode (`mx.grad` / `mx.vjp`):** Solves the adjoint tridiagonal system $A^T \bar{d} = \bar{x}$ by swapping sub- and super-diagonals ($a \leftrightarrow c$) in one additional fused Metal kernel launch. This keeps memory $O(1)$ in $N$ while returning exact gradients with respect to all four inputs $(a, b, c, d)$. Also does automatic reduction across batch dimensions for shared 1D diagonals.
- **Forward mode (`mx.jvp`) & higher-order derivatives:** The custom VJP and JVP call the wrapped Metal solver recursively, so 2nd-order gradients (`mx.grad(mx.grad(...))`) and Hessian-vector products (`mx.jvp(mx.grad(...))`) work out of the box.

### Composable Automatic Differentiation Example

```python
import mlx.core as mx
import tridiag

# Batch of 64 tridiagonal systems of size N = 128 on Apple Silicon GPU
batch_size, n = 64, 128
a = mx.full((n - 1,), -0.4, dtype=mx.float32)
b = mx.full((n,), 2.2, dtype=mx.float32)  # shared diagonally dominant main diagonal
c = mx.full((n - 1,), -0.4, dtype=mx.float32)
x0 = mx.random.normal((batch_size, n))
target = mx.random.normal((batch_size, n))

def loss_fn(b_val):
    # Compose multiple implicit solve steps in a single differentiable graph
    # (method='auto' dispatches to the fused Metal kernel on Apple Silicon)
    x = x0
    for _ in range(3):
        x = tridiag.solve(a, b_val, c, x, axis=-1)
    return mx.mean((x - target) ** 2)

# Backpropagate through all 3 implicit solves wrt the shared diagonal b
loss, grad_b = mx.value_and_grad(loss_fn)(b)
mx.eval(loss, grad_b)
print(f"Loss: {loss.item():.4f}, grad_b shape: {grad_b.shape}")
```

Forward-mode (`mx.jvp`) and 2nd-order derivatives work the same way:

```python
# Directional derivative (JVP) and Hessian-vector product (forward-over-reverse)
v = mx.ones_like(b)
_, (hvp,) = mx.jvp(mx.grad(loss_fn), [b], [v])
```

## Benchmarks & Performance Analysis

Performance comparisons across implementations, system sizes, and batch configurations:
- **Single Systems:** [Tridiagonal Solvers Benchmark](https://pdtyreus.github.io/numerical_methods/tridiagonal_solvers.html)
- **Batch Systems (Apple Silicon GPU & CPU):** [Tridiagonal Solvers: MLX Batch](https://pdtyreus.github.io/numerical_methods/tridiagonal_mlx_batch.html)

<p align="center">
  <img src="https://pdtyreus.github.io/numerical_methods/tridiagonal/all_impl.png" alt="Single System Benchmarks" width="48%" />
  <img src="https://pdtyreus.github.io/numerical_methods/tridiagonal/batch_mlx.png" alt="Batch Benchmarks" width="48%" />
</p>

## Key Features

- **Differentiable GPU Backends (Apple Silicon):**
  - **Fused Metal Kernel (`thomas_metal`):** Custom `mx.fast.metal_kernel` keeping elimination variables in GPU registers, paired with analytic VJP/JVP for fast, low-memory backpropagation.
  - **Pure MLX Solvers (`thomas_mlx`, `cr_mlx`, `pcr_mlx`):** Native MLX implementations supporting full VJP/JVP, graph fusion, and zero-copy GPU data locality.
- **Multidimensional & Batched Solving:**
  - Solve thousands of independent systems simultaneously along any dimension (`axis`) for 2D/3D ADI PDE simulations, splines, and batched ML layers.
  - Supports shared (1D), independent (multidimensional), and mixed diagonal coefficients.
- **Multiple Algorithms & High-Precision CPU Acceleration:**
  - **Thomas Algorithm ([TDMA](https://pdtyreus.github.io/numerical_methods/tridiagonal_thomas.html)):** Sequential CPU (`thomas_numba`) and multi-core `prange` batched CPU (`float32` & `float64`), plus MLX/Metal GPU batch solvers.
  - **Cyclic Reduction ([CR](https://pdtyreus.github.io/numerical_methods/tridiagonal_cyclic_reduction.html)):** Parallel solver for large single systems (`cr_numba`, `cr_numba_parallel`, `cr_mlx`).
  - **Parallel Cyclic Reduction ([PCR](https://pdtyreus.github.io/numerical_methods/tridiagonal_parallel_cyclic_reduction.html)):** Massively parallel single-system solver (`pcr_numba`, `pcr_mlx`).
- **Smart Dispatch:** `method='auto'` automatically picks the best backend based on hardware, array dimensions, dtype, and system size.

## Installation

```bash
# Basic installation (NumPy + Numba CPU solvers)
pip install tridiag

# Installation with MLX & Metal GPU support (Apple Silicon)
pip install "tridiag[mlx]"
```

## Quick Start

### Batched & Multidimensional Systems

```python
import numpy as np
import tridiag

# Solve a batch of 1,000 systems of size N = 256
batch_size, n = 1000, 256
a = np.random.uniform(-1, 0, (n - 1,)).astype(np.float32)
b = np.random.uniform(2, 3, (n,)).astype(np.float32)
c = np.random.uniform(-1, 0, (n - 1,)).astype(np.float32)
d = np.random.uniform(0, 1, (batch_size, n)).astype(np.float32)

# Smart auto-dispatch (routes to thomas_metal for float32 with N <= 2048 on Apple Silicon)
x = tridiag.solve(a, b, c, d, axis=-1, method="auto")

# Or choose an explicit batch backend:
x_metal = tridiag.solve(a, b, c, d, axis=-1, method="thomas_metal")  # Fused Metal GPU kernel
x_mlx   = tridiag.solve(a, b, c, d, axis=-1, method="thomas_mlx")    # Pure MLX GPU
x_cpu   = tridiag.solve(a, b, c, d, axis=-1, method="thomas_numba")  # Multi-core CPU
```

### Single Systems (1D)

```python
import tridiag
from tridiag.utils import generate_tridiagonal_system

# Create a single tridiagonal system (N = 1023)
a, b, c, d, _ = generate_tridiagonal_system(1023)

# Solve using smart auto-dispatch or an explicit method
x       = tridiag.solve(a, b, c, d, method="auto")
x_numba = tridiag.solve(a, b, c, d, method="cr_numba")
x_seq   = tridiag.solve(a, b, c, d, method="thomas_numba")
```

## Choosing a Solver & Precision (`float32` vs `float64`)

Apple Silicon GPUs do not natively support `float64` (double precision):
- Use `float32` for MLX and Metal GPU solvers (passing `float64` raises a `TypeError`).
- Use Numba CPU solvers (`thomas_numba`, `cr_numba`, `cr_numba_parallel`) for `float64` or non-Apple-Silicon hardware.

### Batched Systems ($M$ systems along an `axis`, e.g., 2D/3D grids & ML batches)

| Workload | Method | Notes |
| :--- | :--- | :--- |
| Differentiable / `float32` batches ($N \le 2048$) | `thomas_metal` (or `auto`) | Fastest GPU throughput; analytic implicit VJP/JVP with $O(1)$ graph overhead. |
| Very large $N$ `float32` batches ($N > 2048$) | `thomas_mlx` (or `auto`) | Pure MLX ops; avoids Metal's per-thread local array limit for huge $N$. |
| `float64` or CPU-only | `thomas_numba` (or `auto`) | Multi-core CPU parallelism via Numba `prange`. |

### Single Systems (1D arrays, size $N$)

| System Size ($N$) | Method | Notes |
| :--- | :--- | :--- |
| $N < 10{,}000$ | `thomas_numba` | Lowest overhead sequential JIT code. |
| $10{,}000 < N < 1{,}000{,}000$ | `cr_numba` | Parallel CPU cyclic reduction. |
| $N > 1{,}000{,}000$ (`float32`) | `cr_mlx` or `cr_numba` | Memory-bandwidth bound; `cr_mlx` / `pcr_mlx` also support `mx.grad` & `mx.jvp`. |

## Application Examples

The repository includes complete scientific simulation examples:

- **[2D Thermal Plume Simulation (`examples/thermal_plume_2d_adi.py`)](examples/thermal_plume_2d_adi.py):**
  Simulates advection-diffusion of heat from an off-center continuous heat source in laminar channel flow using the Peaceman-Rachford Alternating Direction Implicit (ADI) scheme. Demonstrates solving non-symmetric tridiagonal systems ($a \ne c$) in alternating horizontal (`axis=1`) and vertical (`axis=0`) batched sweeps.

- **[2D Reaction-Diffusion & Turing Patterns (`examples/reaction_diffusion_2d_adi.py`)](examples/reaction_diffusion_2d_adi.py):**
  Simulates the coupled non-linear Gray-Scott equations to model morphogenetic Turing pattern formation (solitons, spots, branching rings, and labyrinths) across a spatial feed gradient, solved via batched ADI sweeps with zero-flux Neumann boundary conditions.

- **[1D Heat Conduction (`examples/heat_conduction_1d.py` / `examples/heat_conduction_mlx.py`)](examples/heat_conduction_1d.py):**
  Classic 1D transient heat diffusion using Crank-Nicolson implicit time stepping, comparing CPU and MLX differentiable solves.

## Development

Set up a local environment using `poetry`:

1. **Install dependencies:**
   ```bash
   poetry install --all-extras
   ```

2. **Run tests (including MLX/Metal VJP, JVP, and 2nd-order autodiff tests):**
   ```bash
   poetry run pytest
   ```

3. **Run the linter:**
   ```bash
   poetry run ruff check src/ tests/
   ```

4. **Run benchmarks:**
   ```bash
   # Standard single-system benchmark (compares against SciPy baseline)
   poetry run python benchmarks/run_benchmarks.py

   # Massive single systems (up to N=134M)
   poetry run python benchmarks/run_benchmarks.py --massive

   # Include MLX solver
   poetry run python benchmarks/run_benchmarks.py --massive --mlx

   # Batch solver benchmarks
   poetry run python benchmarks/run_batch_benchmarks.py

   # Batch solvers with MLX & Metal (Apple Silicon)
   poetry run python benchmarks/run_batch_benchmarks.py \
      --mlx --dtype float32 --massive --shared
   ```

5. **Run examples:**
   ```bash
   poetry run python examples/thermal_plume_2d_adi.py
   poetry run python examples/reaction_diffusion_2d_adi.py
   poetry run python examples/heat_conduction_1d.py
   ```
