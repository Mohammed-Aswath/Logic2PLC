from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Union

from pydantic import ValidationError

from logic2plc.compiler.ir_schema import PLCProgram, VariableRole, validate_ir


def _format_pydantic_errors(error: ValidationError) -> List[str]:
    formatted = []
    for issue in error.errors():
        location = ".".join(str(item) for item in issue["loc"])
        formatted.append(f"{location}: {issue['msg']}")
    return formatted


def _find_duplicate_names(names: List[str]) -> List[str]:
    counts = Counter(names)
    return sorted([name for name, count in counts.items() if count > 1])


def validate_ir_program(ir_data: Union[Dict[str, Any], PLCProgram]) -> Dict[str, Any]:
    """
    Deterministically validate IR payload before compilation.

    Returns:
        {
            "valid": bool,
            "errors": list[str],
            "warnings": list[str],
        }
    """
    errors: List[str] = []
    warnings: List[str] = []

    if isinstance(ir_data, PLCProgram):
        program = ir_data
    else:
        try:
            program = validate_ir(ir_data)
        except ValidationError as error:
            return {
                "valid": False,
                "errors": _format_pydantic_errors(error),
                "warnings": [],
            }
        except ValueError as error:
            return {
                "valid": False,
                "errors": [str(error)],
                "warnings": [],
            }

    variable_names = [variable.name for variable in program.variables]
    variable_set = set(variable_names)
    duplicate_variables = _find_duplicate_names(variable_names)
    if duplicate_variables:
        errors.append(f"Duplicate variable names: {', '.join(duplicate_variables)}")

    condition_ids = set()
    for condition in program.conditions:
        if condition.id in condition_ids:
            errors.append(f"Duplicate condition id: {condition.id}")
        condition_ids.add(condition.id)

        if not condition.operands:
            errors.append(f"Condition '{condition.id}' has no operands.")

        for operand in condition.operands:
            if operand.var not in variable_set:
                errors.append(
                    f"Condition '{condition.id}' uses undefined variable '{operand.var}'."
                )

    for rule in program.logic:
        if rule.if_condition not in condition_ids:
            errors.append(
                f"Logic rule references undefined condition '{rule.if_condition}'."
            )

        if rule.then_action.set not in variable_set:
            errors.append(
                f"Logic rule assigns undefined variable '{rule.then_action.set}'."
            )

    # Soft rule: each output should have at least one OFF assignment.
    output_variables = [
        variable.name for variable in program.variables if variable.role == VariableRole.OUTPUT
    ]
    for output_name in output_variables:
        has_off = any(
            rule.then_action.set == output_name and rule.then_action.to is False
            for rule in program.logic
        )
        if not has_off:
            warnings.append(
                f"Output '{output_name}' has no explicit OFF condition."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }

