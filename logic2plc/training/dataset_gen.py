from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Callable, Dict, List

from logic2plc.compiler.ir_schema import validate_ir


PROMPT_PREFIX = "You are a PLC generator. Output strict JSON."
DEFAULT_OUTPUT_DIR = Path("logic2plc/training/data")

ACTUATORS = [
    {"name": "motor", "var": "Motor", "program": "MotorControl"},
    {"name": "pump", "var": "Pump", "program": "PumpControl"},
    {"name": "valve", "var": "Valve", "program": "ValveControl"},
]

SENSORS = [
    {"name": "temperature", "var": "Temperature", "base": 40, "span": 40},
    {"name": "pressure", "var": "Pressure", "base": 8, "span": 30},
]

OPERATORS = [
    (">", "GT"),
    ("<", "LT"),
    (">=", "GE"),
    ("<=", "LE"),
]


def _threshold(sensor: Dict[str, object], rng: random.Random) -> int:
    return int(sensor["base"]) + rng.randint(0, int(sensor["span"]))


def _serialize_ir(ir_dict: dict) -> str:
    validated = validate_ir(ir_dict)
    return json.dumps(validated.model_dump(by_alias=True), separators=(",", ":"))


def _sample_simple(rng: random.Random, idx: int) -> Dict[str, str]:
    actuator = rng.choice(ACTUATORS)
    sensor = rng.choice(SENSORS)
    op_symbol, op_code = rng.choice(OPERATORS)
    threshold = _threshold(sensor, rng)

    nl_templates = [
        "Turn {actuator} on when {sensor} {op} {value}",
        "Start the {actuator} if {sensor} {op} {value}",
        "Enable {actuator} whenever {sensor} {op} {value}",
    ]
    nl_input = rng.choice(nl_templates).format(
        actuator=actuator["name"],
        sensor=sensor["name"],
        op=op_symbol,
        value=threshold,
    )

    ir = {
        "program_name": f"{actuator['program']}Simple{idx:03d}",
        "variables": [
            {"name": sensor["var"], "type": "REAL", "role": "input"},
            {"name": actuator["var"], "type": "BOOL", "role": "output"},
        ],
        "conditions": [
            {
                "id": "cond_on",
                "type": "SIMPLE",
                "operands": [{"var": sensor["var"], "op": op_code, "value": threshold}],
                "join": "AND",
            }
        ],
        "logic": [{"if": "cond_on", "then": {"set": actuator["var"], "to": True}}],
    }
    return {"input": nl_input, "output": _serialize_ir(ir)}


def _sample_start_stop(rng: random.Random, idx: int) -> Dict[str, str]:
    actuator = rng.choice(ACTUATORS)
    sensor = rng.choice(SENSORS)
    low = _threshold(sensor, rng)
    high = low + rng.randint(4, 15)

    nl_templates = [
        "Start {actuator} if {sensor} < {low} and stop if {sensor} > {high}",
        "Turn {actuator} on when {sensor} <= {low} and off when {sensor} >= {high}",
        "Run {actuator} below {low} {sensor}, stop above {high}",
    ]
    nl_input = rng.choice(nl_templates).format(
        actuator=actuator["name"],
        sensor=sensor["name"],
        low=low,
        high=high,
    )

    if "<=" in nl_input:
        start_op = "LE"
        stop_op = "GE"
    else:
        start_op = "LT"
        stop_op = "GT"

    ir = {
        "program_name": f"{actuator['program']}Hys{idx:03d}",
        "variables": [
            {"name": sensor["var"], "type": "REAL", "role": "input"},
            {"name": actuator["var"], "type": "BOOL", "role": "output"},
        ],
        "conditions": [
            {
                "id": "cond_start",
                "type": "SIMPLE",
                "operands": [{"var": sensor["var"], "op": start_op, "value": low}],
                "join": "AND",
            },
            {
                "id": "cond_stop",
                "type": "SIMPLE",
                "operands": [{"var": sensor["var"], "op": stop_op, "value": high}],
                "join": "AND",
            },
        ],
        "logic": [
            {"if": "cond_start", "then": {"set": actuator["var"], "to": True}},
            {"if": "cond_stop", "then": {"set": actuator["var"], "to": False}},
        ],
    }
    return {"input": nl_input, "output": _serialize_ir(ir)}


def _sample_multi_condition(rng: random.Random, idx: int) -> Dict[str, str]:
    actuator = rng.choice(ACTUATORS)
    sensor_a, sensor_b = rng.sample(SENSORS, 2)
    op_a_symbol, op_a_code = rng.choice(OPERATORS)
    op_b_symbol, op_b_code = rng.choice(OPERATORS)
    val_a = _threshold(sensor_a, rng)
    val_b = _threshold(sensor_b, rng)

    nl_templates = [
        "Turn {actuator} on when {sensor_a} {op_a} {val_a} and {sensor_b} {op_b} {val_b}",
        "Enable {actuator} only if {sensor_a} {op_a} {val_a} and {sensor_b} {op_b} {val_b}",
        "Start {actuator} when both {sensor_a} {op_a} {val_a} and {sensor_b} {op_b} {val_b}",
    ]
    nl_input = rng.choice(nl_templates).format(
        actuator=actuator["name"],
        sensor_a=sensor_a["name"],
        op_a=op_a_symbol,
        val_a=val_a,
        sensor_b=sensor_b["name"],
        op_b=op_b_symbol,
        val_b=val_b,
    )

    ir = {
        "program_name": f"{actuator['program']}Multi{idx:03d}",
        "variables": [
            {"name": sensor_a["var"], "type": "REAL", "role": "input"},
            {"name": sensor_b["var"], "type": "REAL", "role": "input"},
            {"name": actuator["var"], "type": "BOOL", "role": "output"},
        ],
        "conditions": [
            {
                "id": "cond_on",
                "type": "SIMPLE",
                "operands": [
                    {"var": sensor_a["var"], "op": op_a_code, "value": val_a},
                    {"var": sensor_b["var"], "op": op_b_code, "value": val_b},
                ],
                "join": "AND",
            }
        ],
        "logic": [{"if": "cond_on", "then": {"set": actuator["var"], "to": True}}],
    }
    return {"input": nl_input, "output": _serialize_ir(ir)}


def generate_dataset(num_samples: int = 120, seed: int = 42) -> List[Dict[str, str]]:
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")

    rng = random.Random(seed)
    builders: List[Callable[[random.Random, int], Dict[str, str]]] = [
        _sample_simple,
        _sample_start_stop,
        _sample_multi_condition,
    ]

    dataset = []
    for idx in range(1, num_samples + 1):
        builder = builders[(idx - 1) % len(builders)]
        dataset.append(builder(rng, idx))
    return dataset


def to_sft_records(dataset: List[Dict[str, str]]) -> List[Dict[str, str]]:
    records = []
    for sample in dataset:
        records.append(
            {
                "text": (
                    f"{PROMPT_PREFIX}\n\n"
                    f"Input:\n{sample['input']}\n\n"
                    f"Output:\n{sample['output']}"
                )
            }
        )
    return records


def save_jsonl(records: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic NL->IR dataset.")
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    dataset = generate_dataset(num_samples=args.num_samples, seed=args.seed)
    sft_records = to_sft_records(dataset)

    raw_path = args.output_dir / "ir_pairs.jsonl"
    sft_path = args.output_dir / "sft_train.jsonl"
    save_jsonl(dataset, raw_path)
    save_jsonl(sft_records, sft_path)

    print(f"Generated samples : {len(dataset)}")
    print(f"Raw pairs saved   : {raw_path}")
    print(f"SFT train saved   : {sft_path}")


if __name__ == "__main__":
    main()

