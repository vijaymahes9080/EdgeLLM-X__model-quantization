import ast
import math
import operator
from dataclasses import dataclass, field
from typing import Any, Dict, List


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


class PALSecurityError(ValueError):
    """Raised when a PAL expression violates the restricted AST sandbox."""


@dataclass
class PALResult:
    success: bool
    result: Any = None
    steps: List[str] = field(default_factory=list)
    error: str = ""


class RestrictedPALEngine:
    """Restricted Program-Aided Language (PAL) mathematical reasoning engine.

    Uses strict AST whitelisting — never calls eval() or exec() on arbitrary code.
    """

    MAX_AST_NODES = 128
    MAX_EXPONENT = 1000

    def evaluate(self, code: str) -> PALResult:
        if not code or not code.strip():
            return PALResult(success=False, error="Empty mathematical expression.")

        try:
            tree = ast.parse(code.strip(), mode="exec")
        except SyntaxError as exc:
            return PALResult(success=False, error=f"Syntax error: {exc}")

        if sum(1 for _ in ast.walk(tree)) > self.MAX_AST_NODES:
            return PALResult(success=False, error="Expression exceeds maximum AST node budget.")

        env: Dict[str, Any] = dict(_SAFE_CONSTANTS)
        steps: List[str] = []
        last_val: Any = None

        try:
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        raise PALSecurityError("Only simple variable assignments are allowed.")
                    var_name = stmt.targets[0].id
                    if var_name.startswith("_"):
                        raise PALSecurityError("Private/dunder variable names are forbidden.")
                    val = self._eval_node(stmt.value, env)
                    env[var_name] = val
                    last_val = val
                    steps.append(f"{var_name} = {val}")
                elif isinstance(stmt, ast.Expr):
                    last_val = self._eval_node(stmt.value, env)
                    steps.append(f"expr => {last_val}")
                else:
                    raise PALSecurityError(
                        f"Disallowed statement type: {type(stmt).__name__}. "
                        "Only assignments and expressions are permitted."
                    )
            return PALResult(success=True, result=last_val, steps=steps)
        except (PALSecurityError, ZeroDivisionError, ValueError, TypeError, OverflowError) as exc:
            return PALResult(success=False, steps=steps, error=str(exc))

    def _eval_node(self, node: ast.AST, env: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise PALSecurityError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise PALSecurityError("Access to private/dunder names is forbidden.")
            if node.id in env:
                return env[node.id]
            raise PALSecurityError(f"Undefined symbol: {node.id}")

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _BIN_OPS:
                raise PALSecurityError(f"Disallowed binary operator: {op_type.__name__}")
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            if op_type is ast.Pow and isinstance(right, (int, float)) and abs(right) > self.MAX_EXPONENT:
                raise PALSecurityError("Exponent exceeds safe bound.")
            return _BIN_OPS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _UNARY_OPS:
                raise PALSecurityError(f"Disallowed unary operator: {op_type.__name__}")
            return _UNARY_OPS[op_type](self._eval_node(node.operand, env))

        if isinstance(node, ast.List):
            return [self._eval_node(elt, env) for elt in node.elts]

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise PALSecurityError("Only direct whitelisted function calls are allowed.")
            fn_name = node.func.id
            if fn_name not in _SAFE_FUNCS:
                raise PALSecurityError(f"Function '{fn_name}' is not in the safe math whitelist.")
            if node.keywords:
                raise PALSecurityError("Keyword arguments are not permitted.")
            args = [self._eval_node(a, env) for a in node.args]
            return _SAFE_FUNCS[fn_name](*args)

        raise PALSecurityError(f"Disallowed AST node: {type(node).__name__}")
