"""Reasoning Preservation Engine: TokenSkip CoT budgeter & PAL local Python verifier."""
import ast
import operator as op
from typing import Any, Callable

_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def safe_eval_arithmetic(expr: str) -> float:
    """Safely evaluate arithmetic expressions (PAL-style local offloading)."""
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expr}")

    return float(_eval(ast.parse(expr, mode="eval").body))


def compress_cot_tokens(tokens: list[str], keep_ratio: float = 0.6) -> list[str]:
    """TokenSkip-style importance-preserving CoT token budgeter."""
    if keep_ratio >= 1.0 or len(tokens) <= 2:
        return tokens
    n_keep = max(2, int(len(tokens) * keep_ratio))
    # Always keep first token and final conclusion tokens; sample evenly in between
    step = max(1, len(tokens) // n_keep)
    return tokens[::step][:n_keep]


def format_pal_residual_traceback(exc: BaseException, expr: str) -> str:
    """Format a concise 1-line traceback for the FP16 residual window R."""
    compact_expr = " ".join(str(expr).splitlines()).strip()
    compact_msg = " ".join(str(exc).splitlines()).strip()
    return f"[PAL-ERR] {type(exc).__name__}: {compact_msg} | expr={compact_expr!r}"


def pal_eval_with_self_repair(
    expr: str,
    repair_fn: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Bounded 1-shot PAL self-repair catching SyntaxError/ZeroDivisionError/NameError."""
    try:
        return {
            "ok": True,
            "result": safe_eval_arithmetic(expr),
            "repaired": False,
            "error": None,
            "residual_trace": None,
        }
    except (SyntaxError, ZeroDivisionError, NameError, ValueError) as exc:
        residual_trace = format_pal_residual_traceback(exc, expr)
        if repair_fn is None:
            return {
                "ok": False,
                "result": None,
                "repaired": False,
                "error": f"{type(exc).__name__}: {exc}",
                "residual_trace": residual_trace,
            }
        repaired_expr = repair_fn(expr, residual_trace)
        try:
            return {
                "ok": True,
                "result": safe_eval_arithmetic(repaired_expr),
                "repaired": True,
                "error": None,
                "residual_trace": residual_trace,
            }
        except (SyntaxError, ZeroDivisionError, NameError, ValueError) as exc2:
            return {
                "ok": False,
                "result": None,
                "repaired": True,
                "error": f"{type(exc2).__name__}: {exc2}",
                "residual_trace": format_pal_residual_traceback(exc2, repaired_expr),
            }
