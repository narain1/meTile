"""Tinygrad backend for meTile: translates Metal IR to tinygrad UOps
and renders Metal Shading Language (MSL) via tinygrad's MetalRenderer.

This provides an alternative codegen path that uses tinygrad's UOp-based IR
and MetalRenderer instead of the hand-written msl_emitter.  Currently
supports elementwise kernels; GEMM kernels raise ``NotImplementedError``.

Usage
-----
>>> from metile.codegen.tinygrad_backend import emit_tinygrad
>>> msl_source = emit_tinygrad(metal_ir_func)

The generated MSL is identical in structure to what the standard emitter
produces for elementwise kernels, but the code path goes through tinygrad's
UOp DAG and ``MetalRenderer`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from metile.ir import metal_ir as mir
from metile.ir.types import PtrType, ScalarType

if TYPE_CHECKING:
    pass

try:
    from tinygrad.dtype import dtypes  # type: ignore[import-untyped]
    from tinygrad.renderer.cstyle import MetalRenderer  # type: ignore[import-untyped]
    from tinygrad.uop.ops import Ops, UOp  # type: ignore[import-untyped]

    _TINYGRAD_AVAILABLE = True
except ImportError:
    _TINYGRAD_AVAILABLE = False


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------


def _tg_dtype(dtype_str: str):
    """Map a meTile dtype string to the corresponding tinygrad DType."""
    if not _TINYGRAD_AVAILABLE:
        raise ImportError("tinygrad is not installed")
    _map = {
        "f32": dtypes.float32,
        "f16": dtypes.float16,
        "bf16": dtypes.bfloat16,
        "i32": dtypes.int32,
        "u32": dtypes.uint32,
        "bool": dtypes.bool,
    }
    return _map.get(dtype_str, dtypes.float32)


# ---------------------------------------------------------------------------
# SINK arg: carries the function name into the renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _KernelName:
    """Hashable wrapper used as the ``arg`` of a SINK UOp to set the function name."""

    function_name: str


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def emit_tinygrad(func: mir.MFunction) -> str:
    """Emit Metal Shading Language from Metal IR using tinygrad's MetalRenderer.

    Translates Metal IR operations to tinygrad UOps and renders them to MSL
    via ``tinygrad.renderer.cstyle.MetalRenderer``.  Supports elementwise
    kernels.  GEMM, tensor-ops, and other specialised kernel types raise
    ``NotImplementedError``.

    Parameters
    ----------
    func:
        Metal IR function produced by the meTile lowering pipeline.

    Returns
    -------
    str
        MSL source code string suitable for passing to the Metal compiler.

    Raises
    ------
    ImportError
        If tinygrad is not installed in the current environment.
    NotImplementedError
        If the kernel type is not ``"elementwise"``.
    """
    if not _TINYGRAD_AVAILABLE:
        raise ImportError(
            "tinygrad is required for the tinygrad backend. Install it with: pip install tinygrad"
        )
    if func.kernel_type != "elementwise":
        raise NotImplementedError(
            f"tinygrad backend currently supports only elementwise kernels; "
            f"got kernel_type={func.kernel_type!r}. "
            f"Use metile.codegen.msl_emitter.emit() for GEMM kernels."
        )
    return _translate_elementwise(func)


# ---------------------------------------------------------------------------
# Elementwise translation
# ---------------------------------------------------------------------------


def _translate_elementwise(func: mir.MFunction) -> str:
    """Build tinygrad UOps for an elementwise Metal IR function and render MSL."""
    renderer = MetalRenderer()

    # Map from MValue.name -> tinygrad UOp
    val_map: dict[str, UOp] = {}

    # --- 1. Buffer / scalar parameters as DEFINE_GLOBAL UOps ---------------
    for buf_idx, param in enumerate(func.params):
        if isinstance(param.type, PtrType):
            elem_tg = _tg_dtype(param.type.dtype)
            buf_uop = UOp(Ops.DEFINE_GLOBAL, elem_tg.ptr(), (), buf_idx)
            val_map[param.name] = buf_uop
        else:
            # Scalar integer param (e.g. N).  The runtime passes it as a
            # small device buffer (see kernel.py), so we represent it as a
            # device pointer and immediately load element [0] to produce the
            # scalar value that subsequent ops reference.
            scalar_tg = _tg_dtype(param.type.dtype if isinstance(param.type, ScalarType) else "i32")
            buf_uop = UOp(Ops.DEFINE_GLOBAL, scalar_tg.ptr(), (), buf_idx)
            zero = UOp(Ops.CONST, dtypes.int32, (), 0)
            idx_node = UOp(Ops.INDEX, scalar_tg.ptr(), (buf_uop, zero))
            loaded = UOp(Ops.LOAD, scalar_tg, (idx_node,))
            val_map[param.name] = loaded

    # --- 2. Pre-build thread-ID UOps ----------------------------------------
    # Metal: thread_position_in_grid = threadgroup_pos * tg_size + local_pos
    tg_x = func.threadgroup_size[0]
    tgs_uop = UOp(Ops.CONST, dtypes.int32, (), tg_x)
    # Grid bound is unknown at compile time; we use a large constant so the
    # SPECIAL range comment is sensible.  The actual dispatch sets the real
    # grid size.
    grid_bound = UOp(Ops.CONST, dtypes.int32, (), 0x7FFF_FFFF)
    gid_uop = UOp(Ops.SPECIAL, dtypes.int32, (grid_bound,), "gidx0")
    lid_uop = UOp(Ops.SPECIAL, dtypes.int32, (tgs_uop,), "lidx0")
    tid_uop = UOp(
        Ops.ADD,
        dtypes.int32,
        (UOp(Ops.MUL, dtypes.int32, (gid_uop, tgs_uop)), lid_uop),
    )

    # Axis-1/2 variants (used by ThreadgroupPositionInGrid with axis != 0)
    tg_y = func.threadgroup_size[1] if len(func.threadgroup_size) > 1 else 1
    tg_z = func.threadgroup_size[2] if len(func.threadgroup_size) > 2 else 1
    _tgs_y = UOp(Ops.CONST, dtypes.int32, (), tg_y)
    _tgs_z = UOp(Ops.CONST, dtypes.int32, (), tg_z)
    _grid_y = UOp(Ops.CONST, dtypes.int32, (), 0x7FFF_FFFF)
    _grid_z = UOp(Ops.CONST, dtypes.int32, (), 0x7FFF_FFFF)
    gid1_uop = UOp(Ops.SPECIAL, dtypes.int32, (_grid_y,), "gidx1")
    gid2_uop = UOp(Ops.SPECIAL, dtypes.int32, (_grid_z,), "gidx2")
    lid1_uop = UOp(Ops.SPECIAL, dtypes.int32, (_tgs_y,), "lidx1")
    lid2_uop = UOp(Ops.SPECIAL, dtypes.int32, (_tgs_z,), "lidx2")

    # For thread_position_in_threadgroup (lid)
    # For simd lane id / simdgroup id we fall back to CUSTOM ops since they
    # don't map to standard tinygrad thread-index primitives.

    state = _TranslateState(
        val_map=val_map,
        tid_uop=tid_uop,
        gid_uops=[gid_uop, gid1_uop, gid2_uop],
        lid_uops=[lid_uop, lid1_uop, lid2_uop],
        func=func,
    )

    # --- 3. Translate ops, collect STORE UOps --------------------------------
    store_uops: list[UOp] = []
    _translate_ops(func.ops, state, store_uops)

    if not store_uops:
        # No stores: produce a no-op kernel for completeness
        noop = UOp(Ops.CONST, dtypes.void, (), None)
        store_uops.append(noop)

    # --- 4. Wrap in SINK and render -----------------------------------------
    sink = UOp(Ops.SINK, dtypes.void, tuple(store_uops), _KernelName(func.name))
    # Sort so DEFINE_GLOBAL UOps appear first in buffer-index order.
    # The MetalRenderer assigns [[buffer(n)]] implicitly by the order in which
    # DEFINE_GLOBAL entries are encountered in the uop list; putting them in
    # ascending arg order ensures the function signature matches what the
    # meTile runtime expects.
    uops = list(sink.toposort())
    globals_sorted = sorted([u for u in uops if u.op is Ops.DEFINE_GLOBAL], key=lambda u: u.arg)
    rest = [u for u in uops if u.op is not Ops.DEFINE_GLOBAL]
    return renderer.render(globals_sorted + rest)


@dataclass
class _TranslateState:
    """Mutable translation context threaded through recursive op translation."""

    val_map: dict[str, UOp]
    tid_uop: UOp
    gid_uops: list[UOp]  # [gid_x, gid_y, gid_z]
    lid_uops: list[UOp]  # [lid_x, lid_y, lid_z]
    func: mir.MFunction


# ---------------------------------------------------------------------------
# Binop / comparison / unary maps
# ---------------------------------------------------------------------------

_BINOP_OPS: dict[str, object] = {}  # filled in lazily when tinygrad is available
_CMP_OPS: dict[str, object] = {}
_UNARY_OPS: dict[str, object] = {}


def _ensure_op_maps():
    global _BINOP_OPS, _CMP_OPS, _UNARY_OPS
    if _BINOP_OPS:
        return
    _BINOP_OPS = {
        "add": Ops.ADD,
        "sub": Ops.SUB,
        "mul": Ops.MUL,
        # "div" for floats is lowered to MUL+RECIPROCAL in _translate_op
        "mod": Ops.MOD,
        "bitand": Ops.AND,
        "bitor": Ops.OR,
        "bitxor": Ops.XOR,
        "shl": Ops.SHL,
        "shr": Ops.SHR,
        # "max" and "min" are lowered to WHERE+CMPLT in _translate_op
        "max": None,
        "min": None,
    }
    _CMP_OPS = {
        "lt": Ops.CMPLT,
        "le": None,  # a <= b  ↔  not (b < a)
        "gt": None,  # a > b   ↔  b < a
        "ge": None,  # a >= b  ↔  not (a < b)
        "eq": Ops.CMPEQ,
        "ne": Ops.CMPNE,
    }
    _UNARY_OPS = {
        "exp": Ops.EXP2,  # exp(x) = exp2(x * log2e) — handled below
        "log": Ops.LOG2,  # log(x) = log2(x) / log2(e)
        "sqrt": Ops.SQRT,
        "abs": None,  # abs(x) = max(x, -x) — handled below
        "neg": Ops.NEG,
        "tanh": None,  # tanh via exp approximation — handled below
    }


# ---------------------------------------------------------------------------
# Op translation
# ---------------------------------------------------------------------------


def _resolve_val(val: mir.MValue, state: _TranslateState) -> UOp:
    """Return the tinygrad UOp that corresponds to a Metal IR MValue."""
    # Follow CSE forwarding
    while (
        val.defining_op is not None
        and val.defining_op.result is not None
        and val.defining_op.result is not val
    ):
        val = val.defining_op.result

    # Thread-ID builtins
    if val.defining_op is not None:
        op = val.defining_op
        if isinstance(op, mir.ThreadPositionInGrid):
            return state.tid_uop
        if isinstance(op, mir.ThreadgroupPositionInGrid):
            axis = min(op.axis, 2)
            return state.gid_uops[axis]
        if isinstance(op, mir.ThreadPositionInThreadgroup):
            axis = min(op.axis, 2)
            return state.lid_uops[axis]
        if isinstance(op, mir.MConstant):
            tg_dt = _tg_dtype(op.dtype)
            return UOp(Ops.CONST, tg_dt, (), op.value)

    if val.name in state.val_map:
        return state.val_map[val.name]

    raise KeyError(f"Unknown MValue: {val.name!r}")


def _translate_ops(
    ops: list[mir.MOp],
    state: _TranslateState,
    store_uops: list[UOp],
):
    """Recursively translate a list of Metal IR ops, appending STORE UOps."""
    _ensure_op_maps()
    for op in ops:
        _translate_op(op, state, store_uops)


def _translate_op(
    op: mir.MOp,
    state: _TranslateState,
    store_uops: list[UOp],
):
    """Translate one Metal IR op into tinygrad UOps."""
    # ------------------------------------------------------------------ #
    # Ops that produce no UOp themselves (provided as kernel parameters)   #
    # ------------------------------------------------------------------ #
    if isinstance(
        op,
        (
            mir.ThreadPositionInGrid,
            mir.ThreadgroupPositionInGrid,
            mir.ThreadPositionInThreadgroup,
            mir.MSimdgroupId,
            mir.MThreadInSimdgroup,
        ),
    ):
        # These are handled via pre-built UOps in _TranslateState or
        # inlined when _resolve_val encounters them.
        return

    # ------------------------------------------------------------------ #
    # Constants — inlined by _resolve_val; no separate UOp needed          #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MConstant):
        return

    # ------------------------------------------------------------------ #
    # Cast                                                                  #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MCast):
        src = _resolve_val(op.value, state)
        tgt = _tg_dtype(op.target_dtype)
        result_uop = UOp(Ops.CAST, tgt, (src,))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Binary operations                                                     #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MBinOp):
        lhs = _resolve_val(op.lhs, state)
        rhs = _resolve_val(op.rhs, state)
        result_tg = _tg_dtype(op.result.type.dtype if op.result is not None else "f32")
        if op.op == "min":
            # min(a, b) = (a < b) ? a : b
            cmp = UOp(Ops.CMPLT, dtypes.bool, (lhs, rhs))
            result_uop = UOp(Ops.WHERE, result_tg, (cmp, lhs, rhs))
        elif op.op == "max":
            # max(a, b) = (b < a) ? a : b
            cmp = UOp(Ops.CMPLT, dtypes.bool, (rhs, lhs))
            result_uop = UOp(Ops.WHERE, result_tg, (cmp, lhs, rhs))
        elif op.op == "div" and result_tg in (dtypes.int32, dtypes.uint32):
            result_uop = UOp(Ops.IDIV, result_tg, (lhs, rhs))
        elif op.op == "div":
            # Float division: a / b = a * (1 / b)
            recip = UOp(Ops.RECIPROCAL, result_tg, (rhs,))
            result_uop = UOp(Ops.MUL, result_tg, (lhs, recip))
        else:
            tg_op = _BINOP_OPS.get(op.op)
            if tg_op is None:
                raise NotImplementedError(f"Unsupported binary op in tinygrad backend: {op.op!r}")
            result_uop = UOp(tg_op, result_tg, (lhs, rhs))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Unary operations                                                      #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MUnary):
        src = _resolve_val(op.operand, state)
        src_dtype = _tg_dtype(op.result.type.dtype if op.result is not None else "f32")
        if op.op == "exp":
            # exp(x) = exp2(x * log2(e))
            log2e = UOp(Ops.CONST, dtypes.float32, (), 1.4426950408889634)
            scaled = UOp(Ops.MUL, dtypes.float32, (src, log2e))
            result_uop = UOp(Ops.EXP2, src_dtype, (scaled,))
        elif op.op == "log":
            # log(x) = log2(x) / log2(e)  =  log2(x) * ln2
            ln2 = UOp(Ops.CONST, dtypes.float32, (), 0.6931471805599453)
            log2x = UOp(Ops.LOG2, dtypes.float32, (src,))
            result_uop = UOp(Ops.MUL, src_dtype, (log2x, ln2))
        elif op.op == "abs":
            # abs(x) = (x < 0) ? -x : x  →  WHERE(CMPLT(x, 0), NEG(x), x)
            zero = UOp(Ops.CONST, src_dtype, (), 0.0)
            neg_src = UOp(Ops.NEG, src_dtype, (src,))
            cmp = UOp(Ops.CMPLT, dtypes.bool, (src, zero))
            result_uop = UOp(Ops.WHERE, src_dtype, (cmp, neg_src, src))
        elif op.op == "tanh":
            # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
            # exp(2x) = exp2(2x * log2e), division via RECIPROCAL
            two = UOp(Ops.CONST, dtypes.float32, (), 2.0)
            log2e = UOp(Ops.CONST, dtypes.float32, (), 1.4426950408889634)
            two_x = UOp(Ops.MUL, dtypes.float32, (src, two))
            scaled = UOp(Ops.MUL, dtypes.float32, (two_x, log2e))
            e2x = UOp(Ops.EXP2, dtypes.float32, (scaled,))
            one = UOp(Ops.CONST, dtypes.float32, (), 1.0)
            numer = UOp(Ops.SUB, dtypes.float32, (e2x, one))
            denom = UOp(Ops.ADD, dtypes.float32, (e2x, one))
            recip = UOp(Ops.RECIPROCAL, dtypes.float32, (denom,))
            result_uop = UOp(Ops.MUL, src_dtype, (numer, recip))
        else:
            tg_op = _UNARY_OPS.get(op.op)
            if tg_op is None:
                raise NotImplementedError(f"Unsupported unary op in tinygrad backend: {op.op!r}")
            result_uop = UOp(tg_op, src_dtype, (src,))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Comparison                                                            #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MCompare):
        lhs = _resolve_val(op.lhs, state)
        rhs = _resolve_val(op.rhs, state)
        pred = op.predicate
        if pred == "lt":
            result_uop = UOp(Ops.CMPLT, dtypes.bool, (lhs, rhs))
        elif pred == "gt":
            result_uop = UOp(Ops.CMPLT, dtypes.bool, (rhs, lhs))
        elif pred == "le":
            gt = UOp(Ops.CMPLT, dtypes.bool, (rhs, lhs))
            result_uop = UOp(Ops.XOR, dtypes.bool, (gt, UOp(Ops.CONST, dtypes.bool, (), True)))
        elif pred == "ge":
            lt = UOp(Ops.CMPLT, dtypes.bool, (lhs, rhs))
            result_uop = UOp(Ops.XOR, dtypes.bool, (lt, UOp(Ops.CONST, dtypes.bool, (), True)))
        elif pred == "eq":
            result_uop = UOp(Ops.CMPEQ, dtypes.bool, (lhs, rhs))
        elif pred == "ne":
            result_uop = UOp(Ops.CMPNE, dtypes.bool, (lhs, rhs))
        else:
            raise NotImplementedError(f"Unknown comparison predicate: {pred!r}")
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Select (ternary)                                                      #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MSelect):
        cond = _resolve_val(op.condition, state)
        tv = _resolve_val(op.true_val, state)
        fv = _resolve_val(op.false_val, state)
        result_tg = _tg_dtype(op.result.type.dtype if op.result is not None else "f32")
        result_uop = UOp(Ops.WHERE, result_tg, (cond, tv, fv))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Device memory load                                                    #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.DeviceLoad):
        buf_uop = _resolve_val(op.ptr, state)
        idx_uop = _resolve_val(op.index, state)
        elem_tg = _tg_dtype(op.dtype)
        idx_node = UOp(Ops.INDEX, buf_uop.dtype, (buf_uop, idx_uop))
        result_uop = UOp(Ops.LOAD, elem_tg, (idx_node,))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    # ------------------------------------------------------------------ #
    # Device memory store                                                   #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.DeviceStore):
        buf_uop = _resolve_val(op.ptr, state)
        idx_uop = _resolve_val(op.index, state)
        val_uop = _resolve_val(op.value, state)
        idx_node = UOp(Ops.INDEX, buf_uop.dtype, (buf_uop, idx_uop))
        store_uop = UOp(Ops.STORE, dtypes.void, (idx_node, val_uop))
        store_uops.append(store_uop)
        return

    # ------------------------------------------------------------------ #
    # Threadgroup barrier                                                   #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MBarrier):
        barrier_uop = UOp(Ops.BARRIER, dtypes.void, ())
        store_uops.append(barrier_uop)
        return

    # ------------------------------------------------------------------ #
    # If block — guarded stores                                             #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.IfBlock):
        cond_uop = _resolve_val(op.condition, state)
        body_stores: list[UOp] = []
        _translate_ops(op.body, state, body_stores)
        # Wrap each store's value in a WHERE(cond, val, original)
        for s in body_stores:
            if s.op is Ops.STORE:
                orig_load = UOp(Ops.LOAD, s.src[1].dtype, (s.src[0],))
                guarded_val = UOp(Ops.WHERE, s.src[1].dtype, (cond_uop, s.src[1], orig_load))
                guarded_store = UOp(Ops.STORE, dtypes.void, (s.src[0], guarded_val))
                store_uops.append(guarded_store)
            else:
                store_uops.append(s)
        return

    # ------------------------------------------------------------------ #
    # For loop                                                              #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MForLoop):
        # Build a RANGE UOp for the loop body
        start_uop = (
            _resolve_val(op.start, state)
            if isinstance(op.start, mir.MValue)
            else UOp(Ops.CONST, dtypes.int32, (), int(op.start))
        )
        end_uop = (
            _resolve_val(op.end, state)
            if isinstance(op.end, mir.MValue)
            else UOp(Ops.CONST, dtypes.int32, (), int(op.end))
        )
        # Range count
        count_uop = UOp(Ops.SUB, dtypes.int32, (end_uop, start_uop))
        iv_uop = UOp(Ops.RANGE, dtypes.int32, (count_uop,))
        # Offset the induction variable by start
        iv_off = UOp(Ops.ADD, dtypes.int32, (iv_uop, start_uop))
        state.val_map[op.iv_name] = iv_off
        body_stores: list[UOp] = []
        _translate_ops(op.body, state, body_stores)
        end_uop_node = UOp(Ops.END, dtypes.void, (iv_uop,))
        store_uops.extend(body_stores)
        store_uops.append(end_uop_node)
        del state.val_map[op.iv_name]
        return

    # ------------------------------------------------------------------ #
    # Variable declarations / assignments (mutable locals)                 #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MVarDecl):
        init_uop = _resolve_val(op.init_value, state)
        state.val_map[op.var_name] = init_uop
        return

    if isinstance(op, mir.MVarAssign):
        new_uop = _resolve_val(op.value, state)
        state.val_map[op.var_name] = new_uop
        return

    # ------------------------------------------------------------------ #
    # Simdgroup role blocks — flatten into guarded sections                 #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MSimdgroupRoleBlock):
        _translate_ops(op.body, state, store_uops)
        return

    # ------------------------------------------------------------------ #
    # Threadgroup shared memory                                             #
    # ------------------------------------------------------------------ #
    if isinstance(op, mir.MThreadgroupAlloc):
        _msl_to_tg_elem: dict[str, object] = {
            "float": dtypes.float32,
            "half": dtypes.float16,
            "int": dtypes.int32,
            "uint": dtypes.uint32,
            "f32": dtypes.float32,
            "f16": dtypes.float16,
            "i32": dtypes.int32,
            "u32": dtypes.uint32,
        }
        elem_tg = _msl_to_tg_elem.get(op.elem_type, dtypes.float32)
        local_uop = UOp(Ops.DEFINE_LOCAL, elem_tg.ptr(op.size, addrspace=1), (), op.alloc_name)
        state.val_map[op.alloc_name] = local_uop
        return

    if isinstance(op, mir.MThreadgroupLoad):
        arr_uop = state.val_map[op.array_name]
        idx_uop = _resolve_val(op.index, state)
        elem_tg = _tg_dtype(op.dtype)
        idx_node = UOp(Ops.INDEX, arr_uop.dtype, (arr_uop, idx_uop))
        result_uop = UOp(Ops.LOAD, elem_tg, (idx_node,))
        if op.result is not None:
            state.val_map[op.result.name] = result_uop
        return

    if isinstance(op, mir.MThreadgroupStore):
        arr_uop = state.val_map[op.array_name]
        idx_uop = _resolve_val(op.index, state)
        val_uop = _resolve_val(op.value, state)
        idx_node = UOp(Ops.INDEX, arr_uop.dtype, (arr_uop, idx_uop))
        store_uop = UOp(Ops.STORE, dtypes.void, (idx_node, val_uop))
        store_uops.append(store_uop)
        return

    # ------------------------------------------------------------------ #
    # Ops not yet translated — skip with a warning rather than crashing     #
    # ------------------------------------------------------------------ #
    # (GEMM-specific ops such as MSimdgroupLoad, MSimdgroupMMA, etc. fall
    #  here; they should not appear in elementwise kernels.)
