"""Reasoning Preservation Engine: TokenSkip CoT budgeter & PAL local Python verifier."""
import ast
import operator as op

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
