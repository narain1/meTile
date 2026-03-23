"""Tests for the tinygrad codegen backend.

These tests exercise ``metile.codegen.tinygrad_backend.emit_tinygrad`` by
constructing Metal IR functions (optionally via the Tile IR lowering pipeline)
and verifying that the generated MSL contains the expected fragments.

The tests do **not** require a physical Metal device; they only validate the
code-generation output.  Skip the whole module if tinygrad is not installed.
"""

from __future__ import annotations

import pytest

from metile.codegen.tinygrad_backend import emit_tinygrad
from metile.ir import metal_ir as mir
from metile.ir.types import I32, PtrType, ScalarType

# Skip all tests in this module when tinygrad is unavailable
pytest.importorskip("tinygrad", reason="tinygrad not installed")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_elementwise_func(name: str = "my_kernel") -> mir.MFunction:
    """Build a minimal elementwise Metal IR function (identity copy)."""
    func = mir.MFunction(
        name=f"mtile_{name}",
        kernel_type="elementwise",
        threadgroup_size=(256, 1, 1),
    )
    func.params = [
        mir.MParam("src", PtrType("f32"), is_output=False),
        mir.MParam("dst", PtrType("f32"), is_output=True),
        mir.MParam("N", ScalarType("i32"), is_scalar=True),
    ]

    # Values / ops
    tid_val = func.add_op(mir.ThreadPositionInGrid(axis=0))
    n_buf_val = mir.MValue("N", ScalarType("i32"))
    n_buf_val.defining_op = None

    # Cast N to uint for comparison
    n_cast = func.add_op(mir.MCast(value=n_buf_val, target_dtype="u32"))
    cond = func.add_op(mir.MCompare(predicate="lt", lhs=tid_val, rhs=n_cast))

    src_val = mir.MValue("src", PtrType("f32"))
    dst_val = mir.MValue("dst", PtrType("f32"))

    if_block = mir.IfBlock(condition=cond)
    loaded = mir.DeviceLoad(ptr=src_val, index=tid_val, dtype="f32")
    loaded.result = mir.MValue("loaded", ScalarType("f32"), loaded)
    if_block.body = [
        loaded,
        mir.DeviceStore(ptr=dst_val, index=tid_val, value=loaded.result),
    ]
    func.ops.append(if_block)

    return func


def _build_vector_add_via_lowering() -> mir.MFunction:
    """Build a vector-add Metal IR via the Tile IR lowering pipeline."""
    from metile.compiler.lowering import lower
    from metile.ir import tile_ir as tir

    func = tir.Function(
        name="vector_add",
        params=[
            tir.Param("a", PtrType("f32"), is_output=False),
            tir.Param("b", PtrType("f32"), is_output=False),
            tir.Param("c", PtrType("f32"), is_output=True),
            tir.Param("N", I32),
        ],
        constexprs={"BLOCK": 256},
    )

    a_val = tir.Value("a", PtrType("f32"))
    b_val = tir.Value("b", PtrType("f32"))
    c_val = tir.Value("c", PtrType("f32"))
    n_val = tir.Value("N", I32)

    pid = func.add_op(tir.ProgramId(axis=0))
    blk = func.add_op(tir.Constant(value=256, dtype="i32"))
    pid_x_blk = func.add_op(tir.BinOp(op="mul", lhs=pid, rhs=blk))
    arange_v = func.add_op(tir.Arange(start=pid_x_blk, size=256))
    offs = func.add_op(tir.BinOp(op="add", lhs=pid_x_blk, rhs=arange_v))
    mask = func.add_op(tir.Compare(predicate="lt", lhs=offs, rhs=n_val))
    a_off = func.add_op(tir.PtrOffset(ptr=a_val, offsets=offs))
    a_tile = func.add_op(tir.Load(ptr=a_off, offsets=offs, mask=mask))
    b_off = func.add_op(tir.PtrOffset(ptr=b_val, offsets=offs))
    b_tile = func.add_op(tir.Load(ptr=b_off, offsets=offs, mask=mask))
    s = func.add_op(tir.BinOp(op="add", lhs=a_tile, rhs=b_tile))
    c_off = func.add_op(tir.PtrOffset(ptr=c_val, offsets=offs))
    func.add_op(tir.Store(ptr=c_off, offsets=offs, value=s, mask=mask))

    return lower(func)


# ---------------------------------------------------------------------------
# Tests: basic structure of generated MSL
# ---------------------------------------------------------------------------


def test_emit_tinygrad_returns_string():
    """emit_tinygrad must return a non-empty string."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert isinstance(msl, str)
    assert len(msl) > 0


def test_emit_tinygrad_includes_metal_stdlib():
    """Generated MSL must include metal_stdlib."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "#include <metal_stdlib>" in msl
    assert "using namespace metal;" in msl


def test_emit_tinygrad_has_kernel_keyword():
    """Generated MSL must declare a kernel function."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "kernel void" in msl


def test_emit_tinygrad_uses_function_name():
    """Generated MSL must use the function name from Metal IR."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert func.name in msl


def test_emit_tinygrad_has_gid_lid_params():
    """MetalRenderer always adds gid/lid thread-index parameters."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "threadgroup_position_in_grid" in msl
    assert "thread_position_in_threadgroup" in msl


def test_emit_tinygrad_buffer_count():
    """All buffer parameters must appear in the function signature."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    # 4 params: a, b, c (floats) + N (int) → data0..data3
    for i in range(len(func.params)):
        assert f"data{i}" in msl


def test_emit_tinygrad_buffer_order():
    """Buffer parameters must appear in ascending index order (data0, data1, ...)."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    # Extract the kernel signature line
    sig_line = next(l for l in msl.splitlines() if "kernel void" in l)
    positions = [sig_line.find(f"data{i}") for i in range(len(func.params))]
    assert all(p >= 0 for p in positions), "not all data{n} found in signature"
    assert positions == sorted(positions), "buffers not in ascending order"


def test_emit_tinygrad_float_buffers():
    """Float pointer parameters must use the 'device float*' type."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "device float*" in msl


def test_emit_tinygrad_int_buffer():
    """Integer scalar parameter must appear as a device int* buffer."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "device int*" in msl


def test_emit_tinygrad_arithmetic():
    """Generated kernel body must contain an addition operation."""
    func = _build_vector_add_via_lowering()
    msl = emit_tinygrad(func)
    assert "+" in msl


# ---------------------------------------------------------------------------
# Tests: unary operations via Tile IR → Metal IR → tinygrad backend
# ---------------------------------------------------------------------------


def _build_unary_kernel(op: str) -> mir.MFunction:
    """Build an elementwise unary kernel via the full lowering pipeline."""
    from metile.compiler.lowering import lower
    from metile.ir import tile_ir as tir

    func = tir.Function(
        name=f"unary_{op}",
        params=[
            tir.Param("inp", PtrType("f32"), is_output=False),
            tir.Param("out", PtrType("f32"), is_output=True),
            tir.Param("N", I32),
        ],
        constexprs={"BLOCK": 256},
    )
    inp = tir.Value("inp", PtrType("f32"))
    out = tir.Value("out", PtrType("f32"))
    n = tir.Value("N", I32)
    pid = func.add_op(tir.ProgramId(axis=0))
    blk = func.add_op(tir.Constant(value=256, dtype="i32"))
    pid_x_blk = func.add_op(tir.BinOp(op="mul", lhs=pid, rhs=blk))
    arange_v = func.add_op(tir.Arange(start=pid_x_blk, size=256))
    offs = func.add_op(tir.BinOp(op="add", lhs=pid_x_blk, rhs=arange_v))
    mask = func.add_op(tir.Compare(predicate="lt", lhs=offs, rhs=n))
    inp_off = func.add_op(tir.PtrOffset(ptr=inp, offsets=offs))
    inp_tile = func.add_op(tir.Load(ptr=inp_off, offsets=offs, mask=mask))
    result = func.add_op(tir.Unary(op=op, operand=inp_tile))
    out_off = func.add_op(tir.PtrOffset(ptr=out, offsets=offs))
    func.add_op(tir.Store(ptr=out_off, offsets=offs, value=result, mask=mask))
    return lower(func)


@pytest.mark.parametrize(
    "op,expected_fragment",
    [
        ("sqrt", "sqrt("),
        # exp(x) = exp2(x * log2(e)) — the tinygrad backend scales by log2e then calls exp2
        ("exp", "exp2("),
        # log(x) = log2(x) * ln(2) — the tinygrad backend calls log2 then scales by ln2
        ("log", "log2("),
        ("neg", "-"),
    ],
)
def test_emit_tinygrad_unary_ops(op, expected_fragment):
    """Each unary operation must produce the expected MSL fragment."""
    func = _build_unary_kernel(op)
    msl = emit_tinygrad(func)
    assert expected_fragment in msl, (
        f"Expected {expected_fragment!r} in MSL for unary op {op!r}:\n{msl}"
    )


# ---------------------------------------------------------------------------
# Tests: error handling
# ---------------------------------------------------------------------------


def test_emit_tinygrad_gemm_raises():
    """emit_tinygrad must raise NotImplementedError for GEMM kernels."""
    func = mir.MFunction("test_gemm", kernel_type="gemm")
    with pytest.raises(NotImplementedError, match="elementwise"):
        emit_tinygrad(func)


def test_emit_tinygrad_tensor_ops_raises():
    """emit_tinygrad must raise NotImplementedError for tensor_ops kernels."""
    func = mir.MFunction("test_tops", kernel_type="tensor_ops_gemm")
    with pytest.raises(NotImplementedError, match="elementwise"):
        emit_tinygrad(func)


def test_emit_tinygrad_import_error(monkeypatch):
    """emit_tinygrad must raise ImportError when tinygrad is unavailable."""
    import metile.codegen.tinygrad_backend as tb

    monkeypatch.setattr(tb, "_TINYGRAD_AVAILABLE", False)
    func = mir.MFunction("test_noop", kernel_type="elementwise")
    with pytest.raises(ImportError, match="tinygrad"):
        emit_tinygrad(func)


# ---------------------------------------------------------------------------
# Tests: binary operations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "binop,fragment",
    [
        ("add", "+"),
        ("sub", "-"),
        ("mul", "*"),
    ],
)
def test_emit_tinygrad_binary_ops(binop, fragment):
    """Binary arithmetic ops must appear in the generated MSL."""
    from metile.compiler.lowering import lower
    from metile.ir import tile_ir as tir

    func = tir.Function(
        name=f"binop_{binop}",
        params=[
            tir.Param("a", PtrType("f32"), is_output=False),
            tir.Param("b", PtrType("f32"), is_output=False),
            tir.Param("c", PtrType("f32"), is_output=True),
            tir.Param("N", I32),
        ],
        constexprs={"BLOCK": 128},
    )
    a = tir.Value("a", PtrType("f32"))
    b = tir.Value("b", PtrType("f32"))
    c = tir.Value("c", PtrType("f32"))
    n = tir.Value("N", I32)
    pid = func.add_op(tir.ProgramId(axis=0))
    blk = func.add_op(tir.Constant(value=128, dtype="i32"))
    pidblk = func.add_op(tir.BinOp(op="mul", lhs=pid, rhs=blk))
    arange_v = func.add_op(tir.Arange(start=pidblk, size=128))
    offs = func.add_op(tir.BinOp(op="add", lhs=pidblk, rhs=arange_v))
    mask = func.add_op(tir.Compare(predicate="lt", lhs=offs, rhs=n))
    a_off = func.add_op(tir.PtrOffset(ptr=a, offsets=offs))
    a_t = func.add_op(tir.Load(ptr=a_off, offsets=offs, mask=mask))
    b_off = func.add_op(tir.PtrOffset(ptr=b, offsets=offs))
    b_t = func.add_op(tir.Load(ptr=b_off, offsets=offs, mask=mask))
    res = func.add_op(tir.BinOp(op=binop, lhs=a_t, rhs=b_t))
    c_off = func.add_op(tir.PtrOffset(ptr=c, offsets=offs))
    func.add_op(tir.Store(ptr=c_off, offsets=offs, value=res, mask=mask))

    msl = emit_tinygrad(lower(func))
    assert fragment in msl
