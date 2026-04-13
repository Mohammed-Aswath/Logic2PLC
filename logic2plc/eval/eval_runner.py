from __future__ import annotations

import argparsex
from collections import Counter
import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from logic2plc.compiler.iec_compiler import compile_to_st
from logic2plc.compiler.ir_schema import PLCProgram, validate_ir
from logic2plc.validator.ir_validator import validate_ir_program


BASE_MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"
DEFAULT_ADAPTER_PATH = Path("logic2plc/training/output/deepseek_ir_lora")
DEFAULT_TEST_CASES_PATH = Path("logic2plc/eval/test_cases.json")
DEFAULT_ARTIFACTS_DIR = Path("logic2plc/eval/artifacts")
DEFAULT_TRACKING_DIR = Path("logic2plc/eval/mlruns")

SYSTEM_PROMPT = "You are a PLC generator.\nOutput STRICT JSON only."
MAX_RETRIES = 3
MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 512


@dataclass
class CaseResult:
    case_id: str
    category: str
    input_text: str
    expected_variables: List[str]
    expected_conditions: List[Dict[str, Any]]
    expected_logic: Dict[str, bool]
    raw_output: str
    parsed_ir: Optional[Dict[str, Any]]
    json_valid: bool
    schema_valid: bool
    compile_success: bool
    variable_match_score: float
    condition_accuracy: float
    logic_score: float
    safety_score: float
    semantic_score: float
    json_format_strictness: float
    hallucination_score: float
    determinism_score: float
    schema_precision: float
    retries_used: int
    validation: Dict[str, Any]
    error: str
    st_code: str
    missing_fields: Dict[str, Any]


class ModelRunner:
    def __init__(self, model_name: str, adapter_path: Optional[Path] = None) -> None:
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quant_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

        if self.adapter_path is not None:
            if not self.adapter_path.exists():
                raise FileNotFoundError(f"Adapter path does not exist: {self.adapter_path}")
            self.model = PeftModel.from_pretrained(
                base_model,
                str(self.adapter_path),
                is_trainable=False,
            )
            tokenizer_source = str(self.adapter_path)
        else:
            self.model = base_model
            tokenizer_source = self.model_name

        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _device(self) -> torch.device:
        assert self.model is not None
        try:
            return next(self.model.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def generate(self, user_prompt: str) -> str:
        self.load()
        assert self.model is not None
        assert self.tokenizer is not None

        full_prompt = _format_prompt(self.tokenizer, user_prompt)
        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )
        inputs = {key: value.to(self._device()) for key, value in inputs.items()}

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _load_test_cases(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("test_cases.json must contain a list of test objects.")
    return data


def _build_user_prompt(nl_input: str, previous_error: str = "") -> str:
    error_block = ""
    if previous_error:
        error_block = (
            "\nPrevious attempt failed.\n"
            f"Error: {previous_error}\n"
            "Fix the output and regenerate valid JSON only.\n"
        )

    return (
        "Create PLC IR JSON with this structure:\n"
        "{\n"
        '  "program_name": "ValidIdentifier",\n'
        '  "variables": [{"name":"Var1","type":"BOOL|REAL|INT|DINT|TIME","role":"input|output|internal"}],\n'
        '  "conditions": [{"id":"cond1","type":"SIMPLE","operands":[{"var":"Var1","op":"GT|GE|LT|LE|EQ|NE","value":50}],"join":"AND|OR"}],\n'
        '  "logic": [{"if":"cond1","then":{"set":"Var2","to":true}}]\n'
        "}\n"
        "Rules:\n"
        "- Output JSON only.\n"
        "- No markdown.\n"
        "- No prose.\n"
        f"{error_block}\n"
        f"Input:\n{nl_input}\n"
    )


def _format_prompt(tokenizer: Any, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    return (
        f"System:\n{SYSTEM_PROMPT}\n\n"
        f"User:\n{user_prompt}\n\n"
        "Assistant:\n"
    )


def _find_json_objects(text: str) -> List[str]:
    candidates: List[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start : i + 1])
                    start = -1

    return candidates


def _extract_json_payload(raw_output: str) -> str:
    text = raw_output.strip()

    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    if text.startswith("{") and text.endswith("}"):
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

    for candidate in _find_json_objects(text):
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object found in model output")


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _variable_match_score(expected: List[str], actual: List[str]) -> float:
    if not expected:
        return 1.0
    expected_norm = {item.lower() for item in expected}
    actual_norm = {item.lower() for item in actual}
    matched = len(expected_norm.intersection(actual_norm))
    return matched / len(expected_norm)


def _normalize_condition_tuple(var: Any, op: Any, value: Any) -> Tuple[str, str, str]:
    var_norm = str(var).strip().lower()
    op_norm = str(op).strip().upper()
    if isinstance(value, bool):
        value_norm = "true" if value else "false"
    else:
        value_norm = str(value).strip().lower()
    return (var_norm, op_norm, value_norm)


def _actual_condition_tuples(parsed_ir: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    tuples: List[Tuple[str, str, str]] = []
    for condition in _safe_list(parsed_ir.get("conditions", [])):
        if not isinstance(condition, dict):
            continue
        for operand in _safe_list(condition.get("operands", [])):
            if not isinstance(operand, dict):
                continue
            tuples.append(
                _normalize_condition_tuple(
                    operand.get("var"),
                    operand.get("op"),
                    operand.get("value"),
                )
            )
    return tuples


def _condition_accuracy(
    expected_conditions: List[Dict[str, Any]],
    parsed_ir: Optional[Dict[str, Any]],
) -> float:
    if parsed_ir is None:
        return 0.0

    expected = {
        _normalize_condition_tuple(item.get("var"), item.get("op"), item.get("value"))
        for item in expected_conditions
    }
    actual = set(_actual_condition_tuples(parsed_ir))

    if not expected and not actual:
        return 1.0
    if not expected:
        return 1.0
    if not actual:
        return 0.0

    intersection = len(expected.intersection(actual))
    union = len(expected.union(actual))
    return intersection / union if union else 0.0


def _extract_logic_flags(parsed_ir: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    if parsed_ir is None:
        return {"has_on": False, "has_off": False}

    has_on = False
    has_off = False
    for rule in _safe_list(parsed_ir.get("logic", [])):
        if not isinstance(rule, dict):
            continue
        action = rule.get("then", {})
        if not isinstance(action, dict):
            continue
        value = action.get("to")
        if value is True:
            has_on = True
        if value is False:
            has_off = True
    return {"has_on": has_on, "has_off": has_off}


def _logic_completeness_score(
    expected_logic: Dict[str, bool],
    parsed_ir: Optional[Dict[str, Any]],
) -> float:
    flags = _extract_logic_flags(parsed_ir)
    checks: List[float] = []

    if expected_logic.get("has_on", False):
        checks.append(1.0 if flags["has_on"] else 0.0)
    if expected_logic.get("has_off", False):
        checks.append(1.0 if flags["has_off"] else 0.0)

    if not checks:
        return 1.0
    return sum(checks) / len(checks)


def _safety_score(
    expected_conditions: List[Dict[str, Any]],
    parsed_ir: Optional[Dict[str, Any]],
) -> float:
    if parsed_ir is None:
        return 0.0

    flags = _extract_logic_flags(parsed_ir)
    has_off_condition = flags["has_off"]
    interlock_expected = len(expected_conditions) > 1
    interlock_present = any(
        isinstance(condition, dict) and len(_safe_list(condition.get("operands", []))) > 1
        for condition in _safe_list(parsed_ir.get("conditions", []))
    )

    checks = [1.0 if has_off_condition else 0.0]
    checks.append(1.0 if (not interlock_expected or interlock_present) else 0.0)
    return sum(checks) / len(checks)


def _missing_fields(
    expected_variables: List[str],
    expected_conditions: List[Dict[str, Any]],
    expected_logic: Dict[str, bool],
    parsed_ir: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if parsed_ir is None:
        return {
            "missing_variables": expected_variables,
            "missing_conditions": expected_conditions,
            "missing_logic": expected_logic,
        }

    actual_vars = {
        item.get("name", "").lower()
        for item in _safe_list(parsed_ir.get("variables", []))
        if isinstance(item, dict)
    }
    missing_variables = [
        name for name in expected_variables if name.lower() not in actual_vars
    ]

    actual_conditions = set(_actual_condition_tuples(parsed_ir))
    missing_conditions = []
    for item in expected_conditions:
        normalized = _normalize_condition_tuple(item.get("var"), item.get("op"), item.get("value"))
        if normalized not in actual_conditions:
            missing_conditions.append(item)

    flags = _extract_logic_flags(parsed_ir)
    missing_logic: Dict[str, bool] = {}
    if expected_logic.get("has_on", False) and not flags["has_on"]:
        missing_logic["has_on"] = True
    if expected_logic.get("has_off", False) and not flags["has_off"]:
        missing_logic["has_off"] = True

    return {
        "missing_variables": missing_variables,
        "missing_conditions": missing_conditions,
        "missing_logic": missing_logic,
    }


def _schema_shape_stats(candidate: Optional[Dict[str, Any]]) -> Dict[str, float]:
    if candidate is None or not isinstance(candidate, dict):
        return {
            "avg_key_match": 0.0,
            "exact_ratio": 0.0,
            "unexpected_keys": 0.0,
            "missing_keys": 0.0,
            "objects_seen": 0.0,
        }

    expected_top = {"program_name", "variables", "conditions", "logic"}
    expected_variable = {"name", "type", "role"}
    expected_condition = {"id", "type", "operands", "join"}
    expected_operand = {"var", "op", "value"}
    expected_logic = {"if", "then"}
    expected_then = {"set", "to"}

    key_scores: List[float] = []
    exact_matches = 0
    objects_seen = 0
    unexpected_keys = 0
    missing_keys = 0

    def score_object(obj: Any, expected_keys: set[str]) -> None:
        nonlocal exact_matches, objects_seen, unexpected_keys, missing_keys
        if not isinstance(obj, dict):
            key_scores.append(0.0)
            objects_seen += 1
            missing_keys += len(expected_keys)
            return

        keys = set(obj.keys())
        intersection = len(keys.intersection(expected_keys))
        union = len(keys.union(expected_keys))
        key_scores.append(intersection / union if union else 1.0)

        extra = keys - expected_keys
        missing = expected_keys - keys
        unexpected_keys += len(extra)
        missing_keys += len(missing)
        objects_seen += 1
        if not extra and not missing:
            exact_matches += 1

    score_object(candidate, expected_top)

    for variable in _safe_list(candidate.get("variables", [])):
        score_object(variable, expected_variable)

    for condition in _safe_list(candidate.get("conditions", [])):
        score_object(condition, expected_condition)
        if isinstance(condition, dict):
            for operand in _safe_list(condition.get("operands", [])):
                score_object(operand, expected_operand)

    for rule in _safe_list(candidate.get("logic", [])):
        score_object(rule, expected_logic)
        if isinstance(rule, dict):
            score_object(rule.get("then", {}), expected_then)

    avg_key_match = sum(key_scores) / len(key_scores) if key_scores else 0.0
    exact_ratio = (exact_matches / objects_seen) if objects_seen else 0.0

    return {
        "avg_key_match": avg_key_match,
        "exact_ratio": exact_ratio,
        "unexpected_keys": float(unexpected_keys),
        "missing_keys": float(missing_keys),
        "objects_seen": float(objects_seen),
    }


def _json_format_strictness(candidate: Optional[Dict[str, Any]]) -> float:
    stats = _schema_shape_stats(candidate)
    return (stats["avg_key_match"] + stats["exact_ratio"]) / 2.0


def _schema_precision(candidate: Optional[Dict[str, Any]]) -> float:
    if candidate is None or not isinstance(candidate, dict):
        return 0.0

    variable_types = {"BOOL", "REAL", "INT", "DINT", "TIME"}
    variable_roles = {"input", "output", "internal"}
    condition_types = {"SIMPLE"}
    condition_ops = {"GT", "GE", "LT", "LE", "EQ", "NE"}
    join_ops = {"AND", "OR"}

    checks = 0
    passed = 0

    def add_check(ok: bool) -> None:
        nonlocal checks, passed
        checks += 1
        if ok:
            passed += 1

    for key in ["program_name", "variables", "conditions", "logic"]:
        add_check(key in candidate)

    add_check(isinstance(candidate.get("program_name"), str))
    add_check(isinstance(candidate.get("variables"), list))
    add_check(isinstance(candidate.get("conditions"), list))
    add_check(isinstance(candidate.get("logic"), list))

    for variable in _safe_list(candidate.get("variables", [])):
        add_check(isinstance(variable, dict))
        if not isinstance(variable, dict):
            continue
        add_check("name" in variable and isinstance(variable.get("name"), str))
        add_check("type" in variable and variable.get("type") in variable_types)
        add_check("role" in variable and variable.get("role") in variable_roles)

    for condition in _safe_list(candidate.get("conditions", [])):
        add_check(isinstance(condition, dict))
        if not isinstance(condition, dict):
            continue
        add_check("id" in condition and isinstance(condition.get("id"), str))
        add_check("type" in condition and condition.get("type") in condition_types)
        add_check("operands" in condition and isinstance(condition.get("operands"), list))
        add_check("join" in condition and condition.get("join") in join_ops)

        for operand in _safe_list(condition.get("operands", [])):
            add_check(isinstance(operand, dict))
            if not isinstance(operand, dict):
                continue
            add_check("var" in operand and isinstance(operand.get("var"), str))
            add_check("op" in operand and operand.get("op") in condition_ops)
            add_check("value" in operand)
            add_check(
                isinstance(operand.get("value"), (str, int, float, bool))
            )

    for rule in _safe_list(candidate.get("logic", [])):
        add_check(isinstance(rule, dict))
        if not isinstance(rule, dict):
            continue
        add_check("if" in rule and isinstance(rule.get("if"), str))
        add_check("then" in rule and isinstance(rule.get("then"), dict))
        then = rule.get("then", {})
        if isinstance(then, dict):
            add_check("set" in then and isinstance(then.get("set"), str))
            add_check("to" in then)
            add_check(isinstance(then.get("to"), (str, int, float, bool)))

    return (passed / checks) if checks else 0.0


def _hallucination_score(
    expected_variables: List[str],
    expected_conditions: List[Dict[str, Any]],
    candidate: Optional[Dict[str, Any]],
) -> float:
    if candidate is None or not isinstance(candidate, dict):
        return 0.0

    expected_var_set = {item.lower() for item in expected_variables}
    actual_vars = {
        item.get("name", "").lower()
        for item in _safe_list(candidate.get("variables", []))
        if isinstance(item, dict)
    }
    extra_vars = len([name for name in actual_vars if name and name not in expected_var_set])
    var_component = 1.0 - (extra_vars / max(1, len(actual_vars)))

    expected_conds = {
        _normalize_condition_tuple(item.get("var"), item.get("op"), item.get("value"))
        for item in expected_conditions
    }
    actual_conds = set(_actual_condition_tuples(candidate))
    extra_conditions = len(actual_conds - expected_conds)
    cond_component = 1.0 - (extra_conditions / max(1, len(actual_conds)))

    shape_stats = _schema_shape_stats(candidate)
    unexpected_fields = int(shape_stats["unexpected_keys"])
    field_component = 1.0 - min(1.0, unexpected_fields / 5.0)

    return max(0.0, (var_component + cond_component + field_component) / 3.0)


def _determinism_score(
    runner: ModelRunner,
    input_text: str,
    num_runs: int = 3,
) -> Tuple[float, List[str]]:
    prompt = _build_user_prompt(input_text)
    outputs: List[str] = []
    for _ in range(num_runs):
        try:
            outputs.append(runner.generate(prompt))
        except Exception as error:
            outputs.append(f"__ERROR__:{error}")

    if not outputs:
        return 0.0, []

    frequency = Counter(outputs)
    max_identical = frequency.most_common(1)[0][1]
    return max_identical / len(outputs), outputs


def _evaluate_case(runner: ModelRunner, case: Dict[str, Any], case_index: int) -> CaseResult:
    case_id = str(case.get("case_id", f"case_{case_index:03d}"))
    category = str(case.get("category", "uncategorized")).strip().lower()
    input_text = str(case["input"])
    expected_variables = [str(item) for item in case.get("expected_variables", [])]
    expected_conditions = [
        {
            "var": item.get("var"),
            "op": item.get("op"),
            "value": item.get("value"),
        }
        for item in case.get("expected_conditions", [])
    ]
    expected_logic = case.get("expected_logic", {"has_on": True, "has_off": False})

    determinism_score, deterministic_outputs = _determinism_score(runner, input_text, num_runs=3)

    last_error = ""
    last_raw = ""
    retries_used = MAX_RETRIES
    parsed_ir: Optional[Dict[str, Any]] = None
    parsed_candidate: Optional[Dict[str, Any]] = None
    json_valid = False
    schema_valid = False
    validation_payload: Dict[str, Any] = {"valid": False, "errors": [], "warnings": []}
    st_code = ""

    for attempt in range(1, MAX_RETRIES + 1):
        retries_used = attempt
        prompt = _build_user_prompt(input_text, previous_error=last_error)
        try:
            if attempt == 1 and deterministic_outputs:
                last_raw = deterministic_outputs[0]
            else:
                last_raw = runner.generate(prompt)
            json_payload = _extract_json_payload(last_raw)
            parsed = json.loads(json_payload)
            parsed_candidate = parsed
            json_valid = True
            program = validate_ir(parsed)
            schema_valid = True
            parsed_ir = program.model_dump(by_alias=True)
            validation_payload = validate_ir_program(program)
            if not validation_payload["valid"]:
                last_error = "; ".join(validation_payload["errors"]) or "Validator failed."
                continue

            st_code = compile_to_st(program)
            variable_score = _variable_match_score(
                expected_variables,
                [variable["name"] for variable in parsed_ir["variables"]],
            )
            condition_score = _condition_accuracy(expected_conditions, parsed_ir)
            logic_score = _logic_completeness_score(expected_logic, parsed_ir)
            safety = _safety_score(expected_conditions, parsed_ir)
            semantic = (variable_score + condition_score + logic_score) / 3.0
            format_score = _json_format_strictness(parsed_candidate)
            hallucination = _hallucination_score(
                expected_variables, expected_conditions, parsed_candidate
            )
            schema_precision = _schema_precision(parsed_candidate)
            return CaseResult(
                case_id=case_id,
                category=category,
                input_text=input_text,
                expected_variables=expected_variables,
                expected_conditions=expected_conditions,
                expected_logic=expected_logic,
                raw_output=last_raw,
                parsed_ir=parsed_ir,
                json_valid=json_valid,
                schema_valid=schema_valid,
                compile_success=True,
                variable_match_score=variable_score,
                condition_accuracy=condition_score,
                logic_score=logic_score,
                safety_score=safety,
                semantic_score=semantic,
                json_format_strictness=format_score,
                hallucination_score=hallucination,
                determinism_score=determinism_score,
                schema_precision=schema_precision,
                retries_used=retries_used,
                validation=validation_payload,
                error="",
                st_code=st_code,
                missing_fields=_missing_fields(
                    expected_variables,
                    expected_conditions,
                    expected_logic,
                    parsed_ir if parsed_ir is not None else parsed_candidate,
                ),
            )
        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            last_error = str(error)
        except Exception as error:
            last_error = str(error)

    variable_score = _variable_match_score(
        expected_variables,
        [item.get("name", "") for item in parsed_ir.get("variables", [])] if parsed_ir else [],
    )
    condition_score = _condition_accuracy(expected_conditions, parsed_ir)
    logic_score = _logic_completeness_score(expected_logic, parsed_ir)
    safety = _safety_score(expected_conditions, parsed_ir)
    semantic = (variable_score + condition_score + logic_score) / 3.0
    format_score = _json_format_strictness(parsed_candidate)
    hallucination = _hallucination_score(
        expected_variables, expected_conditions, parsed_candidate
    )
    schema_precision = _schema_precision(parsed_candidate)

    return CaseResult(
        case_id=case_id,
        category=category,
        input_text=input_text,
        expected_variables=expected_variables,
        expected_conditions=expected_conditions,
        expected_logic=expected_logic,
        raw_output=last_raw,
        parsed_ir=parsed_ir,
        json_valid=json_valid,
        schema_valid=schema_valid,
        compile_success=False,
        variable_match_score=variable_score,
        condition_accuracy=condition_score,
        logic_score=logic_score,
        safety_score=safety,
        semantic_score=semantic,
        json_format_strictness=format_score,
        hallucination_score=hallucination,
        determinism_score=determinism_score,
        schema_precision=schema_precision,
        retries_used=retries_used,
        validation=validation_payload,
        error=last_error,
        st_code=st_code,
        missing_fields=_missing_fields(
            expected_variables,
            expected_conditions,
            expected_logic,
            parsed_ir if parsed_ir is not None else parsed_candidate,
        ),
    )


def _aggregate_metrics(results: List[CaseResult]) -> Dict[str, float]:
    total = len(results)
    json_valid = sum(1 for item in results if item.json_valid)
    schema_valid = sum(1 for item in results if item.schema_valid)
    compile_success = sum(1 for item in results if item.compile_success)
    variable_match = sum(item.variable_match_score for item in results) / total if total else 0.0
    condition_accuracy = sum(item.condition_accuracy for item in results) / total if total else 0.0
    logic_score = sum(item.logic_score for item in results) / total if total else 0.0
    safety = sum(item.safety_score for item in results) / total if total else 0.0
    semantic = sum(item.semantic_score for item in results) / total if total else 0.0
    json_format_strictness = (
        sum(item.json_format_strictness for item in results) / total if total else 0.0
    )
    hallucination_score = (
        sum(item.hallucination_score for item in results) / total if total else 0.0
    )
    determinism_score = (
        sum(item.determinism_score for item in results) / total if total else 0.0
    )
    schema_precision = (
        sum(item.schema_precision for item in results) / total if total else 0.0
    )
    retry_count = sum(item.retries_used for item in results) / total if total else 0.0
    total_retry_count = sum(item.retries_used for item in results)

    return {
        "json_valid_rate": json_valid / total if total else 0.0,
        "schema_valid_rate": schema_valid / total if total else 0.0,
        "compile_success_rate": compile_success / total if total else 0.0,
        "variable_match_score": variable_match,
        "avg_condition_accuracy": condition_accuracy,
        "avg_logic_score": logic_score,
        "safety_score": safety,
        "semantic_score": semantic,
        "avg_json_format_strictness": json_format_strictness,
        "avg_hallucination_score": hallucination_score,
        "avg_determinism_score": determinism_score,
        "avg_schema_precision": schema_precision,
        "retry_count": retry_count,
        "total_retry_count": float(total_retry_count),
    }


def _distribution_metrics(results: List[CaseResult]) -> Dict[str, float]:
    metric_extractors = {
        "json_valid": lambda item: 1.0 if item.json_valid else 0.0,
        "schema_valid": lambda item: 1.0 if item.schema_valid else 0.0,
        "compile_success": lambda item: 1.0 if item.compile_success else 0.0,
        "variable_match_score": lambda item: float(item.variable_match_score),
        "condition_accuracy": lambda item: float(item.condition_accuracy),
        "logic_score": lambda item: float(item.logic_score),
        "safety_score": lambda item: float(item.safety_score),
        "semantic_score": lambda item: float(item.semantic_score),
        "json_format_strictness": lambda item: float(item.json_format_strictness),
        "hallucination_score": lambda item: float(item.hallucination_score),
        "determinism_score": lambda item: float(item.determinism_score),
        "schema_precision": lambda item: float(item.schema_precision),
        "retries_used": lambda item: float(item.retries_used),
    }

    output: Dict[str, float] = {}
    for metric_name, extractor in metric_extractors.items():
        values = [extractor(item) for item in results]
        if not values:
            output[f"{metric_name}_mean"] = 0.0
            output[f"{metric_name}_std"] = 0.0
            output[f"{metric_name}_min"] = 0.0
            output[f"{metric_name}_max"] = 0.0
            continue

        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance)
        output[f"{metric_name}_mean"] = mean
        output[f"{metric_name}_std"] = std
        output[f"{metric_name}_min"] = min(values)
        output[f"{metric_name}_max"] = max(values)

    return output


def _sanitize_category(category: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in category.lower()).strip("_")


def _category_level_metrics(results: List[CaseResult]) -> Dict[str, float]:
    grouped: Dict[str, List[CaseResult]] = {}
    for item in results:
        grouped.setdefault(item.category, []).append(item)

    metric_extractors = {
        "json_valid_rate": lambda item: 1.0 if item.json_valid else 0.0,
        "schema_valid_rate": lambda item: 1.0 if item.schema_valid else 0.0,
        "compile_success_rate": lambda item: 1.0 if item.compile_success else 0.0,
        "variable_match_score": lambda item: float(item.variable_match_score),
        "condition_accuracy": lambda item: float(item.condition_accuracy),
        "logic_score": lambda item: float(item.logic_score),
        "safety_score": lambda item: float(item.safety_score),
        "semantic_score": lambda item: float(item.semantic_score),
        "json_format_strictness": lambda item: float(item.json_format_strictness),
        "hallucination_score": lambda item: float(item.hallucination_score),
        "determinism_score": lambda item: float(item.determinism_score),
        "schema_precision": lambda item: float(item.schema_precision),
        "retry_count": lambda item: float(item.retries_used),
    }

    output: Dict[str, float] = {}
    for category, items in grouped.items():
        category_key = _sanitize_category(category)
        for metric_name, extractor in metric_extractors.items():
            values = [extractor(item) for item in items]
            output[f"{metric_name}_{category_key}"] = (
                sum(values) / len(values) if values else 0.0
            )

    return output


def _serialize_results(results: List[CaseResult]) -> List[Dict[str, Any]]:
    serialized = []
    for item in results:
        serialized.append(
            {
                "case_id": item.case_id,
                "category": item.category,
                "input": item.input_text,
                "expected_variables": item.expected_variables,
                "expected_conditions": item.expected_conditions,
                "expected_logic": item.expected_logic,
                "raw_output": item.raw_output,
                "parsed_ir": item.parsed_ir,
                "json_valid": item.json_valid,
                "schema_valid": item.schema_valid,
                "compile_success": item.compile_success,
                "variable_match_score": item.variable_match_score,
                "condition_accuracy": item.condition_accuracy,
                "logic_score": item.logic_score,
                "safety_score": item.safety_score,
                "semantic_score": item.semantic_score,
                "json_format_strictness": item.json_format_strictness,
                "hallucination_score": item.hallucination_score,
                "determinism_score": item.determinism_score,
                "schema_precision": item.schema_precision,
                "retries_used": item.retries_used,
                "validation": item.validation,
                "error": item.error,
                "st_code": item.st_code,
                "missing_fields": item.missing_fields,
            }
        )
    return serialized


def _print_report(base_metrics: Dict[str, float], tuned_metrics: Dict[str, float]) -> None:
    metric_order = [
        "json_valid_rate",
        "schema_valid_rate",
        "compile_success_rate",
        "variable_match_score",
        "avg_condition_accuracy",
        "avg_logic_score",
        "safety_score",
        "semantic_score",
        "avg_json_format_strictness",
        "avg_hallucination_score",
        "avg_determinism_score",
        "avg_schema_precision",
        "retry_count",
    ]
    print("BASE MODEL:")
    for key in metric_order:
        value = base_metrics.get(key, 0.0)
        print(f"  {key}: {value:.4f}")
    print("")
    print("FINE-TUNED:")
    for key in metric_order:
        value = tuned_metrics.get(key, 0.0)
        print(f"  {key}: {value:.4f}")


def _write_artifacts(
    artifacts_dir: Path,
    model_type: str,
    results: List[CaseResult],
    metrics: Dict[str, float],
) -> Path:
    model_dir = artifacts_dir / model_type
    model_dir.mkdir(parents=True, exist_ok=True)

    results_path = model_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(_serialize_results(results), handle, indent=2)

    metrics_path = model_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    st_dir = model_dir / "st_outputs"
    st_dir.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(results, start=1):
        if item.st_code:
            with (st_dir / f"case_{index:03d}.st").open("w", encoding="utf-8") as handle:
                handle.write(item.st_code + "\n")

    return model_dir


def _log_mlflow(
    model_type: str,
    metrics: Dict[str, float],
    artifact_dir: Path,
    tracking_dir: Path,
    model_name: str,
    adapter_path: Optional[Path],
) -> None:
    try:
        import mlflow
    except Exception as error:
        print(f"[MLflow] Skipped logging for {model_type}: {error}")
        return

    tracking_uri = tracking_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Logic2PLC_Phase7_Eval")

    with mlflow.start_run(run_name=model_type):
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("base_model_name", model_name)
        mlflow.log_param("adapter_path", str(adapter_path) if adapter_path else "none")
        for key, value in metrics.items():
            mlflow.log_metric(key, float(value))
        mlflow.log_artifacts(str(artifact_dir), artifact_path=model_type)


def _write_failed_cases(
    artifacts_dir: Path,
    base_results: List[CaseResult],
    tuned_results: List[CaseResult],
) -> None:
    failed_cases: List[Dict[str, Any]] = []
    for model_type, results in [
        ("base_model", base_results),
        ("fine_tuned_model", tuned_results),
    ]:
        for item in results:
            if item.compile_success:
                continue
            failed_cases.append(
                {
                    "model_type": model_type,
                    "case_id": item.case_id,
                    "category": item.category,
                    "input": item.input_text,
                    "raw_output": item.raw_output,
                    "error": item.error,
                    "missing_fields": item.missing_fields,
                }
            )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    failed_path = artifacts_dir / "failed_cases.json"
    with failed_path.open("w", encoding="utf-8") as handle:
        json.dump(failed_cases, handle, indent=2)


def _write_full_results(
    artifacts_dir: Path,
    base_results: List[CaseResult],
    tuned_results: List[CaseResult],
) -> None:
    full_results: List[Dict[str, Any]] = []

    for model_type, results in [
        ("base_model", base_results),
        ("fine_tuned_model", tuned_results),
    ]:
        for item in results:
            full_results.append(
                {
                    "case_id": item.case_id,
                    "category": item.category,
                    "input": item.input_text,
                    "model_type": model_type,
                    "json_valid": item.json_valid,
                    "schema_valid": item.schema_valid,
                    "compile_success": item.compile_success,
                    "variable_match_score": item.variable_match_score,
                    "condition_accuracy": item.condition_accuracy,
                    "logic_score": item.logic_score,
                    "safety_score": item.safety_score,
                    "semantic_score": item.semantic_score,
                    "json_format_strictness": item.json_format_strictness,
                    "hallucination_score": item.hallucination_score,
                    "determinism_score": item.determinism_score,
                    "schema_precision": item.schema_precision,
                    "retries_used": item.retries_used,
                    "error": item.error,
                }
            )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    full_results_path = artifacts_dir / "full_results.json"
    with full_results_path.open("w", encoding="utf-8") as handle:
        json.dump(full_results, handle, indent=2)


def run_evaluation(
    test_cases_path: Path = DEFAULT_TEST_CASES_PATH,
    model_name: str = BASE_MODEL_NAME,
    adapter_path: Path = DEFAULT_ADAPTER_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    tracking_dir: Path = DEFAULT_TRACKING_DIR,
) -> None:
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    test_cases = _load_test_cases(test_cases_path)

    base_runner = ModelRunner(model_name=model_name, adapter_path=None)
    tuned_runner = ModelRunner(model_name=model_name, adapter_path=adapter_path)

    base_results = [
        _evaluate_case(base_runner, case, case_index=index + 1)
        for index, case in enumerate(test_cases)
    ]
    base_runner.unload()

    tuned_results = [
        _evaluate_case(tuned_runner, case, case_index=index + 1)
        for index, case in enumerate(test_cases)
    ]
    tuned_runner.unload()

    base_metrics = _aggregate_metrics(base_results)
    tuned_metrics = _aggregate_metrics(tuned_results)
    base_distribution = _distribution_metrics(base_results)
    tuned_distribution = _distribution_metrics(tuned_results)
    base_by_category = _category_level_metrics(base_results)
    tuned_by_category = _category_level_metrics(tuned_results)

    base_metrics_all = {**base_metrics, **base_distribution, **base_by_category}
    tuned_metrics_all = {**tuned_metrics, **tuned_distribution, **tuned_by_category}

    base_artifacts = _write_artifacts(
        artifacts_dir, "base_model", base_results, base_metrics_all
    )
    tuned_artifacts = _write_artifacts(
        artifacts_dir, "fine_tuned_model", tuned_results, tuned_metrics_all
    )

    _log_mlflow(
        model_type="base_model",
        metrics=base_metrics_all,
        artifact_dir=base_artifacts,
        tracking_dir=tracking_dir,
        model_name=model_name,
        adapter_path=None,
    )
    _log_mlflow(
        model_type="fine_tuned_model",
        metrics=tuned_metrics_all,
        artifact_dir=tuned_artifacts,
        tracking_dir=tracking_dir,
        model_name=model_name,
        adapter_path=adapter_path,
    )

    _write_failed_cases(artifacts_dir, base_results, tuned_results)
    _write_full_results(artifacts_dir, base_results, tuned_results)
    _print_report(base_metrics, tuned_metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned Logic2PLC models.")
    parser.add_argument("--test-cases", type=Path, default=DEFAULT_TEST_CASES_PATH)
    parser.add_argument("--model-name", default=BASE_MODEL_NAME)
    parser.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--tracking-dir", type=Path, default=DEFAULT_TRACKING_DIR)
    args = parser.parse_args()

    run_evaluation(
        test_cases_path=args.test_cases,
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        artifacts_dir=args.artifacts_dir,
        tracking_dir=args.tracking_dir,
    )


if __name__ == "__main__":
    main()
