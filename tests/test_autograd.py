"""Autograd (VJP, JVP, and higher-order) tests for MLX/Metal solvers."""

import numpy as np
import pytest

import tridiag
from tridiag.utils import generate_tridiagonal_batch_system, generate_tridiagonal_system

mx = pytest.importorskip("mlx.core")


def _to_numpy(x):
    """Convert an MLX array to a NumPy array."""
    return np.array(x.tolist(), dtype=np.float32)


def _make_batch_system(m: int, n: int, shared_diagonals: bool = False, seed: int = 42):
    """Create a diagonally dominant float32 MLX batch system and loss weights."""
    a, b, c, d, _ = generate_tridiagonal_batch_system(
        m, n, shared_diagonals=shared_diagonals, seed=seed
    )
    rng = np.random.default_rng(seed + 1)
    weights = rng.standard_normal((m, n)).astype(np.float32)
    return (
        mx.array(a.astype(np.float32)),
        mx.array(b.astype(np.float32)),
        mx.array(c.astype(np.float32)),
        mx.array(d.astype(np.float32)),
        mx.array(weights),
    )


def _make_tangents(a, b, c, d, seed: int = 123):
    """Create random float32 tangent arrays matching the shapes of (a, b, c, d)."""
    rng = np.random.default_rng(seed)
    return tuple(
        mx.array(rng.standard_normal(arr.shape).astype(np.float32))
        for arr in (a, b, c, d)
    )


@pytest.mark.parametrize("shared_diagonals", [False, True])
@pytest.mark.parametrize("n", [2, 5, 32])
def test_thomas_metal_vjp_matches_thomas_mlx(shared_diagonals, n):
    """Verify reverse-mode gradients of thomas_metal match thomas_mlx."""
    m = 7
    a, b, c, d, weights = _make_batch_system(m, n, shared_diagonals=shared_diagonals)

    def make_loss(method):
        def loss_fn(a_, b_, c_, d_):
            x = tridiag.solve(a_, b_, c_, d_, method=method)
            return mx.sum(weights * x)

        return loss_fn

    grads_metal = mx.grad(make_loss("thomas_metal"), argnums=(0, 1, 2, 3))(a, b, c, d)
    grads_mlx = mx.grad(make_loss("thomas_mlx"), argnums=(0, 1, 2, 3))(a, b, c, d)
    mx.eval(*grads_metal, *grads_mlx)

    for g_metal, g_mlx, primal in zip(grads_metal, grads_mlx, (a, b, c, d), strict=True):
        assert g_metal.shape == primal.shape
        np.testing.assert_allclose(_to_numpy(g_metal), _to_numpy(g_mlx), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "shared_flags",
    [
        (True, False, True),
        (False, True, False),
        (True, True, False),
    ],
)
def test_thomas_metal_vjp_mixed_diagonals(shared_flags):
    """Verify forward pass and VJP with mixed 1D/2D diagonals."""
    m, n = 6, 12
    a_2d, b_2d, c_2d, d, weights = _make_batch_system(m, n, shared_diagonals=False, seed=7)
    a_1d, b_1d, c_1d, _, _ = _make_batch_system(m, n, shared_diagonals=True, seed=7)

    a = a_1d if shared_flags[0] else a_2d
    b = b_1d if shared_flags[1] else b_2d
    c = c_1d if shared_flags[2] else c_2d

    def make_loss(method):
        def loss_fn(a_, b_, c_, d_):
            x = tridiag.solve(a_, b_, c_, d_, method=method)
            return mx.sum(weights * x)

        return loss_fn

    val_metal, grads_metal = mx.value_and_grad(
        make_loss("thomas_metal"), argnums=(0, 1, 2, 3)
    )(a, b, c, d)
    val_mlx, grads_mlx = mx.value_and_grad(
        make_loss("thomas_mlx"), argnums=(0, 1, 2, 3)
    )(a, b, c, d)
    mx.eval(val_metal, val_mlx, *grads_metal, *grads_mlx)

    np.testing.assert_allclose(_to_numpy(val_metal), _to_numpy(val_mlx), rtol=1e-4, atol=1e-4)
    for g_metal, g_mlx, primal in zip(grads_metal, grads_mlx, (a, b, c, d), strict=True):
        assert g_metal.shape == primal.shape
        np.testing.assert_allclose(_to_numpy(g_metal), _to_numpy(g_mlx), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shared_diagonals", [False, True])
def test_thomas_metal_jvp_all_tangents(shared_diagonals):
    """Verify forward-mode JVP of thomas_metal matches thomas_mlx for all inputs."""
    m, n = 6, 16
    a, b, c, d, _ = _make_batch_system(m, n, shared_diagonals=shared_diagonals, seed=11)
    da, db, dc, dd = _make_tangents(a, b, c, d)

    outs_metal, jvps_metal = mx.jvp(
        lambda a_, b_, c_, d_: tridiag.solve(a_, b_, c_, d_, method="thomas_metal"),
        [a, b, c, d],
        [da, db, dc, dd],
    )
    outs_mlx, jvps_mlx = mx.jvp(
        lambda a_, b_, c_, d_: tridiag.solve(a_, b_, c_, d_, method="thomas_mlx"),
        [a, b, c, d],
        [da, db, dc, dd],
    )
    mx.eval(outs_metal[0], jvps_metal[0], outs_mlx[0], jvps_mlx[0])

    np.testing.assert_allclose(
        _to_numpy(outs_metal[0]), _to_numpy(outs_mlx[0]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        _to_numpy(jvps_metal[0]), _to_numpy(jvps_mlx[0]), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("shared_diagonals", [False, True])
@pytest.mark.parametrize("arg_idx", [0, 1, 2, 3])
def test_thomas_metal_jvp_partial_tangents(shared_diagonals, arg_idx):
    """Verify JVP when only one input is differentiated (remaining tangents are None)."""
    m, n = 5, 10
    primals = list(_make_batch_system(m, n, shared_diagonals=shared_diagonals, seed=19)[:4])
    tangents = list(_make_tangents(*primals, seed=29))

    def make_single_arg_fn(method):
        def fn(val):
            args = list(primals)
            args[arg_idx] = val
            return tridiag.solve(*args, method=method)

        return fn

    _, jvp_metal = mx.jvp(
        make_single_arg_fn("thomas_metal"), [primals[arg_idx]], [tangents[arg_idx]]
    )
    _, jvp_mlx = mx.jvp(
        make_single_arg_fn("thomas_mlx"), [primals[arg_idx]], [tangents[arg_idx]]
    )
    mx.eval(jvp_metal[0], jvp_mlx[0])

    np.testing.assert_allclose(
        _to_numpy(jvp_metal[0]), _to_numpy(jvp_mlx[0]), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("shared_diagonals", [False, True])
def test_thomas_metal_vjp_jvp_adjoint_identity(shared_diagonals):
    """Verify <cotangent, JVP(v)> == <VJP(cotangent), v> for thomas_metal."""
    m, n = 8, 15
    a, b, c, d, cotangent = _make_batch_system(
        m, n, shared_diagonals=shared_diagonals, seed=31
    )
    da, db, dc, dd = _make_tangents(a, b, c, d, seed=37)

    def fn(a_, b_, c_, d_):
        return tridiag.solve(a_, b_, c_, d_, method="thomas_metal")

    _, jvps = mx.jvp(fn, [a, b, c, d], [da, db, dc, dd])
    _, vjps = mx.vjp(fn, [a, b, c, d], [cotangent])

    lhs = mx.sum(cotangent * jvps[0])
    rhs = sum(mx.sum(g * t) for g, t in zip(vjps, (da, db, dc, dd), strict=True))
    mx.eval(lhs, rhs)

    np.testing.assert_allclose(_to_numpy(lhs), _to_numpy(rhs), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shared_diagonals", [False, True])
def test_thomas_metal_second_order_grad(shared_diagonals):
    """Verify 2nd-order reverse-over-reverse and forward-over-reverse derivatives."""
    m, n = 5, 10
    a, b, c, d, weights = _make_batch_system(
        m, n, shared_diagonals=shared_diagonals, seed=41
    )
    rng = np.random.default_rng(43)
    v = mx.array(rng.standard_normal(b.shape).astype(np.float32))

    def make_loss_b(method):
        def loss_b(b_):
            x = tridiag.solve(a, b_, c, d, method=method)
            return mx.sum(weights * x * x)

        return loss_b

    # Reverse-over-reverse Hessian-vector product
    grad_b_metal = mx.grad(make_loss_b("thomas_metal"))
    grad_b_mlx = mx.grad(make_loss_b("thomas_mlx"))

    hvp_rev_metal = mx.grad(lambda b_: mx.sum(grad_b_metal(b_) * v))(b)
    hvp_rev_mlx = mx.grad(lambda b_: mx.sum(grad_b_mlx(b_) * v))(b)

    # Forward-over-reverse Hessian-vector product
    _, hvp_fwd_metal = mx.jvp(grad_b_metal, [b], [v])

    mx.eval(hvp_rev_metal, hvp_rev_mlx, hvp_fwd_metal[0])

    np.testing.assert_allclose(
        _to_numpy(hvp_rev_metal), _to_numpy(hvp_rev_mlx), rtol=1e-3, atol=1e-3
    )
    np.testing.assert_allclose(
        _to_numpy(hvp_fwd_metal[0]), _to_numpy(hvp_rev_mlx), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("shared_diagonals", [False, True])
def test_thomas_metal_grad_multidim_axis(axis, shared_diagonals):
    """Verify gradients through 3D arrays along arbitrary solve axes."""
    shape = (3, 4, 6)
    n = shape[axis]
    axis_norm = axis if axis >= 0 else axis + len(shape)
    diag_shape = list(shape)
    diag_shape[axis_norm] = n - 1
    diag_shape = tuple(diag_shape)

    rng = np.random.default_rng(53 + axis_norm)
    if shared_diagonals:
        a_np = rng.uniform(0.1, 0.5, (n - 1,)).astype(np.float32)
        c_np = rng.uniform(0.1, 0.5, (n - 1,)).astype(np.float32)
        b_np = rng.uniform(2.0, 3.0, (n,)).astype(np.float32)
    else:
        a_np = rng.uniform(0.1, 0.5, diag_shape).astype(np.float32)
        c_np = rng.uniform(0.1, 0.5, diag_shape).astype(np.float32)
        b_np = rng.uniform(2.0, 3.0, shape).astype(np.float32)
    d_np = rng.standard_normal(shape).astype(np.float32)
    w_np = rng.standard_normal(shape).astype(np.float32)

    a, b, c, d, w = (mx.array(x) for x in (a_np, b_np, c_np, d_np, w_np))

    def make_loss(method):
        def loss_fn(a_, b_, c_, d_):
            x = tridiag.solve(a_, b_, c_, d_, axis=axis, method=method)
            return mx.sum(w * x)

        return loss_fn

    grads_metal = mx.grad(make_loss("thomas_metal"), argnums=(0, 1, 2, 3))(a, b, c, d)
    grads_mlx = mx.grad(make_loss("thomas_mlx"), argnums=(0, 1, 2, 3))(a, b, c, d)
    mx.eval(*grads_metal, *grads_mlx)

    for g_metal, g_mlx, primal in zip(grads_metal, grads_mlx, (a, b, c, d), strict=True):
        assert g_metal.shape == primal.shape
        np.testing.assert_allclose(_to_numpy(g_metal), _to_numpy(g_mlx), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("method", ["cr_mlx", "pcr_mlx"])
@pytest.mark.parametrize("n", [2, 3, 5, 15, 32])
def test_1d_mlx_vjp_matches_thomas_mlx(method, n):
    """Verify reverse-mode gradients of 1D MLX solvers match batch thomas_mlx."""
    a_np, b_np, c_np, d_np, _ = generate_tridiagonal_system(n, seed=61 + n)
    rng = np.random.default_rng(71 + n)
    w_np = rng.standard_normal((n,)).astype(np.float32)

    a, b, c, d, w = (mx.array(x.astype(np.float32)) for x in (a_np, b_np, c_np, d_np, w_np))

    def loss_1d(a_, b_, c_, d_):
        return mx.sum(w * tridiag.solve(a_, b_, c_, d_, method=method))

    def loss_ref(a_, b_, c_, d_):
        # thomas_mlx is batch-only (ndim > 1), so promote the 1D RHS to a batch of
        # size 1 (shape (1, n)) and squeeze back to use it as a reference solver.
        return mx.sum(w * tridiag.solve(a_, b_, c_, d_[None, :], method="thomas_mlx")[0])

    grads_1d = mx.grad(loss_1d, argnums=(0, 1, 2, 3))(a, b, c, d)
    grads_ref = mx.grad(loss_ref, argnums=(0, 1, 2, 3))(a, b, c, d)
    mx.eval(*grads_1d, *grads_ref)

    for g_1d, g_ref, primal in zip(grads_1d, grads_ref, (a, b, c, d), strict=True):
        assert g_1d.shape == primal.shape
        np.testing.assert_allclose(_to_numpy(g_1d), _to_numpy(g_ref), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("method", ["cr_mlx", "pcr_mlx"])
@pytest.mark.parametrize("n", [3, 10, 15])
def test_1d_mlx_jvp_matches_thomas_mlx(method, n):
    """Verify forward-mode JVP of 1D MLX solvers matches batch thomas_mlx."""
    a_np, b_np, c_np, d_np, _ = generate_tridiagonal_system(n, seed=83 + n)
    a, b, c, d = (mx.array(x.astype(np.float32)) for x in (a_np, b_np, c_np, d_np))
    da, db, dc, dd = _make_tangents(a, b, c, d, seed=97 + n)

    _, jvp_1d = mx.jvp(
        lambda a_, b_, c_, d_: tridiag.solve(a_, b_, c_, d_, method=method),
        [a, b, c, d],
        [da, db, dc, dd],
    )
    # Promote 1D RHS to a batch of size 1 so batch-only thomas_mlx can act as reference.
    _, jvp_ref = mx.jvp(
        lambda a_, b_, c_, d_: tridiag.solve(a_, b_, c_, d_[None, :], method="thomas_mlx")[0],
        [a, b, c, d],
        [da, db, dc, dd],
    )
    mx.eval(jvp_1d[0], jvp_ref[0])

    np.testing.assert_allclose(
        _to_numpy(jvp_1d[0]), _to_numpy(jvp_ref[0]), rtol=1e-4, atol=1e-4
    )
