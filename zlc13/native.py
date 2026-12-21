"""Optional native endgame solver. Build locally with python -m zlc13.native."""
import ctypes as C
from functools import cache, partial
from pathlib import Path
import subprocess
import sys

from .endgame import Solution, _active, _bits, _margin
from .game import CROSS

LIB = Path(__file__).resolve().parents[1] / "experiments/swing/native" / (
    "solve.dll" if sys.platform == "win32" else "solve.so")


@cache
def _library(witness=False):
    if not LIB.is_file():
        raise FileNotFoundError("Build the optional solver with python -m zlc13.native")
    lib = C.CDLL(str(LIB))
    fn = lib.prove if witness else lib.evaluate
    fn.argtypes = [C.POINTER(C.c_uint64), C.c_int, C.c_int, C.c_int64, C.c_int, C.c_int,
                   C.POINTER(C.c_int64), C.POINTER(C.c_uint64)]
    fn.restype = C.c_int
    return fn


def has_proof():
    """Older local builds support only the original full-score solver."""
    if not LIB.is_file():
        return False
    try:
        _library(True)
    except AttributeError:
        return False
    return True


@cache
def _puct():
    fn = getattr(C.CDLL(str(LIB)), "puct", None)
    if fn is not None:
        fn.argtypes = [C.c_void_p]*4 + [C.c_int, C.c_float]
        fn.restype = C.c_int
    return fn


def selector(visits, q, prior, legal):
    """Bind fixed-size buffers once and keep the arrays alive for the native call."""
    fn = _puct()
    arrays = visits, q, prior, legal
    if not fn or any(x.shape != (169,) or not x.flags.c_contiguous or x.dtype != dtype
                     for x, dtype in zip(arrays, ("int32", "float32", "float32", "bool"))):
        return None
    return partial(fn, *(x.ctypes.data_as(C.c_void_p) for x in arrays))


def evaluate(rows, cap, *, power=16, window=(-65, 65), actions=False, witness=False):
    """A bound outside the open window, or an exact score inside. None on timeout."""
    if actions and window != (-65, 65):
        raise ValueError("Optimal actions require a full search window")
    if witness and (actions or window[1] - window[0] != 2):
        raise ValueError("A single witness needs the draw threshold +/- 1")
    if not rows or len(rows) > 64 or any(not 0 < r < 1 << 64 for r in rows):
        raise ValueError("Expected 1 to 64 nonempty 64-bit adjacency rows")
    nodes, optimal = C.c_int64(), C.c_uint64()
    data = (C.c_uint64 * len(rows))(*rows)
    score = _library(witness)(data, len(rows), power, cap, *window, C.byref(nodes),
                              C.byref(optimal) if actions or witness else None)
    if score == -999:
        return None, 0, nodes.value
    if score == -997:
        raise MemoryError("Native solver could not allocate its transposition table")
    if score == -998:
        raise ValueError("Invalid interaction graph or window")
    return score, optimal.value, nodes.value


def _graph(state, limit):
    active = _active(state, limit)
    if active is None:
        return None
    a, b = active
    if max(a.bit_count(), b.bit_count()) > 64:
        return None
    moves = [bit.bit_length()-1 for bit in _bits(a)]
    index = {bit: 1 << j for j, bit in enumerate(_bits(b))}
    rows = [sum(index[h] for h in _bits(CROSS[i] & b)) for i in moves]
    return moves, rows


def prove(state, limit, *, cap=2_000_000):
    """For black -1 only, return (mover's WDL, one attaining move), or None."""
    graph = _graph(state, limit)
    if graph is None:
        return None
    moves, rows = graph
    d = state.own.bit_count() - state.opp.bit_count()
    # For f(z)=z-[z>0], f(2)=+1 and f(-1)=-1. These are the two
    # side-to-move margins that make the game a draw at black -1.
    target = (2 if state.black else -1) - d
    value, mask, _ = evaluate(rows, cap, window=(target-1, target+1), witness=True)
    if value is not None:
        return (value > target) - (value < target), moves[mask.bit_length()-1]


def solve(state, limit, *, actions=True):
    graph = _graph(state, limit)
    if graph is None:
        return None
    moves, rows = graph
    swing, mask, _ = evaluate(rows, 2_000_000 if actions else 200_000, actions=actions)
    if swing is None:
        return None
    best = tuple(moves[bit.bit_length()-1] for bit in _bits(mask))
    return Solution(_margin(state, swing), swing, best)


def exact_leaf(state, limit):
    solution = solve(state, limit, actions=False)
    return None if solution is None else solution.raw_black


if __name__ == "__main__":
    LIB.parent.mkdir(exist_ok=True, parents=True)
    flags = ["-static", "-mpopcnt"] if sys.platform == "win32" else ["-fPIC", "-march=native"]
    subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-shared", *flags,
                    str(Path(__file__).with_suffix(".cpp")), "-o", str(LIB)], check=True)
    print(LIB)
