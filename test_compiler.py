import argparse
import json

from logic2plc.agents.ir_generator import generate_ir
from logic2plc.compiler.iec_compiler import compile_to_st
from logic2plc.compiler.ir_schema import PLCProgram
from logic2plc.validator.ir_validator import validate_ir_program


NL_INPUT = "Turn motor on when temperature > 50"

FALLBACK_IR = {
    "program_name": "MotorControl",
    "variables": [
        {"name": "Temperature", "type": "REAL", "role": "input"},
        {"name": "Motor", "type": "BOOL", "role": "output"},
    ],
    "conditions": [
        {
            "id": "cond_on",
            "type": "SIMPLE",
            "operands": [{"var": "Temperature", "op": "GT", "value": 50}],
            "join": "AND",
        }
    ],
    "logic": [
        {
            "if": "cond_on",
            "then": {"set": "Motor", "to": True},
        }
    ],
}


def run_pipeline(skip_llm: bool = False) -> None:
    print("Input:")
    print(NL_INPUT)

    # Step 1: Generate IR (LLM output is always re-validated before use).
    if skip_llm:
        ir_data = FALLBACK_IR
        print("\nIR source: fallback (--skip-llm enabled)")
    else:
        ir_data = generate_ir(NL_INPUT)
        print("\nIR source: LLM (fine-tuned LoRA)")

    print("\nGenerated IR:")
    print(json.dumps(ir_data, indent=2))

    # Step 2: Validate IR deterministically.
    validation_result = validate_ir_program(ir_data)
    print("\nValidation result:")
    print(json.dumps(validation_result, indent=2))

    if not validation_result["valid"]:
        print("\nCompilation skipped due to validation errors.")
        return

    # Step 3: Compile validated IR to IEC Structured Text.
    program = PLCProgram.model_validate(ir_data)
    st_code = compile_to_st(program)
    print("\nCompiled ST:")
    print(st_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip model inference and use deterministic fallback IR.",
    )
    args = parser.parse_args()
    run_pipeline(skip_llm=args.skip_llm)
