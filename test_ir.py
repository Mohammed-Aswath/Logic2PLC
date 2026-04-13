import json

from logic2plc.agents.ir_generator import IRGenerationError, generate_ir_with_debug
from logic2plc.compiler.ir_schema import PLCProgram


TEST_CASES = [
    {
        "input": "Turn motor on when temperature > 50",
        "expect_var_contains": ["temp", "motor"],
        "expect_ops_values": [("GT", 50)],
    },
    {
        "input": "Start pump if pressure < 10 and stop if > 20",
        "expect_var_contains": ["pressure", "pump"],
        "expect_ops_values": [("LT", 10), ("GT", 20)],
    },
]


def _semantic_check(parsed_ir: dict, case: dict) -> tuple[bool, str]:
    variable_names = [var["name"].lower() for var in parsed_ir["variables"]]
    all_operands = []
    for condition in parsed_ir["conditions"]:
        all_operands.extend(condition["operands"])

    for token in case["expect_var_contains"]:
        if not any(token in variable for variable in variable_names):
            return False, f"Missing expected variable token: '{token}'"

    for op, value in case["expect_ops_values"]:
        if not any(
            operand["op"] == op and operand["value"] == value for operand in all_operands
        ):
            return False, f"Missing expected operand: op={op}, value={value}"

    return True, "Semantic checks passed"


def run_test_case(case: dict) -> None:
    nl_input = case["input"]
    print("=" * 80)
    print(f"Input: {nl_input}")

    try:
        result = generate_ir_with_debug(nl_input)

        print("\nRaw output:")
        print(result.raw_output)

        print("\nParsed IR:")
        print(json.dumps(result.parsed_ir, indent=2))

        PLCProgram.model_validate(result.parsed_ir)
        semantic_ok, semantic_msg = _semantic_check(result.parsed_ir, case)
        if not semantic_ok:
            print("\nValidation result: FAIL")
            print(f"Semantic check: {semantic_msg}")
            print(f"Attempts used: {result.attempts}")
            return

        print("\nValidation result: PASS")
        print(f"Semantic check: {semantic_msg}")
        print(f"Attempts used: {result.attempts}")
    except IRGenerationError as error:
        print("\nValidation result: FAIL")
        print(f"Generation error: {error}")
    except Exception as error:
        print("\nValidation result: FAIL")
        print(f"Unexpected error: {error}")


if __name__ == "__main__":
    for case in TEST_CASES:
        run_test_case(case)
