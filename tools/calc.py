import ast
import operator

from pydantic import BaseModel, Field, ValidationError

MAX_EXPONENT = 100

BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPERATORS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class CalcInput(BaseModel):
    expression: str = Field(description="Arithmetic expression, e.g. '(62.4 - 48.9) / 48.9 * 100'")


CALC_TOOL = {
    "name": "calc",
    "description": (
        "Evaluate an arithmetic expression exactly. Use it for every calculation "
        "(growth rates, percentages, sums, ratios) instead of doing math yourself. "
        "Supports numbers, + - * / % ** and parentheses."
    ),
    "input_schema": CalcInput.model_json_schema(),
}


def evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](evaluate_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left = evaluate_node(node.left)
        right = evaluate_node(node.right)
        # A huge exponent like 9**9**9 would hang the process instead of failing.
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent {right} is larger than {MAX_EXPONENT}")
        return BINARY_OPERATORS[type(node.op)](left, right)
    raise ValueError(f"unsupported syntax: {ast.unparse(node)}")


def format_number(value: int | float) -> str:
    if isinstance(value, float):
        return str(round(value, 10))
    return str(value)


def run_calc(tool_input: dict) -> str:
    try:
        expression = CalcInput.model_validate(tool_input).expression
        tree = ast.parse(expression, mode="eval")
        return format_number(evaluate_node(tree.body))
    except ValidationError as error:
        return f"error: invalid input: {error}"
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"error: {error}"
