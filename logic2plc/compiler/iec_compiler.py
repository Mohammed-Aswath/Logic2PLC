from __future__ import annotations

from typing import Any, Dict

from logic2plc.compiler.ir_schema import ComparisonOperator, JoinOperator, PLCProgram, validate_ir


COMPARISON_MAP = {
    ComparisonOperator.GT: ">",
    ComparisonOperator.GE: ">=",
    ComparisonOperator.LT: "<",
    ComparisonOperator.LE: "<=",
    ComparisonOperator.EQ: "=",
    ComparisonOperator.NE: "<>",
}

JOIN_MAP = {
    JoinOperator.AND: "AND",
    JoinOperator.OR: "OR",
}


def _format_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        if value.upper() in {"TRUE", "FALSE"}:
            return value.upper()
        return f"'{value}'"
    return str(value)


def _compile_condition_expression(condition) -> str:
    join_token = f" {JOIN_MAP[condition.join]} "
    operand_tokens = []
    for operand in condition.operands:
        operator = COMPARISON_MAP[operand.op]
        literal = _format_literal(operand.value)
        operand_tokens.append(f"{operand.var} {operator} {literal}")
    return join_token.join(operand_tokens)


def compile_to_st(ir: PLCProgram) -> str:
    """Compile validated IR into deterministic IEC 61131-3 Structured Text."""
    condition_lookup = {
        condition.id: _compile_condition_expression(condition)
        for condition in ir.conditions
    }

    lines = [
        f"PROGRAM {ir.program_name}",
        "",
        "VAR",
    ]

    for variable in ir.variables:
        lines.append(f"    {variable.name} : {variable.type.value};")

    lines.extend(
        [
            "END_VAR",
            "",
        ]
    )

    for index, rule in enumerate(ir.logic):
        keyword = "IF" if index == 0 else "ELSIF"
        expression = condition_lookup.get(rule.if_condition)
        if expression is None:
            raise ValueError(f"Unknown condition reference '{rule.if_condition}'.")

        lines.append(f"{keyword} {expression} THEN")
        lines.append(
            f"    {rule.then_action.set} := {_format_literal(rule.then_action.to)};"
        )

    if ir.logic:
        lines.append("END_IF;")

    return "\n".join(lines)


def compile_ir_dict_to_st(ir_data: Dict[str, Any]) -> str:
    """Helper for callers that have raw dict IR payloads."""
    program = validate_ir(ir_data)
    return compile_to_st(program)

