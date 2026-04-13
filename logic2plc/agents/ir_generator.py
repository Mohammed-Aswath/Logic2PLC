from __future__ import annotations

import gc
import json
import os
import re
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from peft import PeftModel
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from logic2plc.compiler.ir_schema import PLCProgram, validate_ir


SYSTEM_PROMPT = (
    "You are a PLC generator.\n"
    "Output STRICT JSON only."
)

MODEL_NAME = os.getenv("LOGIC2PLC_MODEL_NAME", "deepseek-ai/deepseek-coder-6.7b-instruct")
DEFAULT_ADAPTER_PATH = (
    Path(__file__).resolve().parents[1] / "training" / "output" / "deepseek_ir_lora"
)
ADAPTER_PATH = Path(os.getenv("LOGIC2PLC_LORA_PATH", str(DEFAULT_ADAPTER_PATH)))
MAX_RETRIES = 3
MAX_NEW_TOKENS = 512
MAX_INPUT_TOKENS = 1024
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_model: Optional[Any] = None
_tokenizer: Optional[Any] = None
_last_raw_output: str = ""
_last_error: str = ""


class IRGenerationError(RuntimeError):
    """Raised when IR generation fails after retries."""


@dataclass(frozen=True)
class GenerationDebug:
    raw_output: str
    parsed_ir: Dict[str, Any]
    validation_result: bool
    attempts: int


def set_model_resources(model: Any, tokenizer: Any) -> None:
    """Inject an already-loaded model/tokenizer (preferred for memory safety)."""
    global _model, _tokenizer
    _model = model
    _tokenizer = tokenizer


def get_last_raw_output() -> str:
    return _last_raw_output


def get_last_error() -> str:
    return _last_error


def _get_model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model_if_needed() -> None:
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"LoRA adapter not found at '{ADAPTER_PATH}'. "
            "Run fine-tuning first or set LOGIC2PLC_LORA_PATH."
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    _model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH), is_trainable=False)
    _model.eval()

    _tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_PATH), trust_remote_code=True)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token


def _build_user_prompt(nl_input: str, previous_error: str = "") -> str:
    error_block = ""
    if previous_error:
        error_block = (
            "\nPrevious attempt failed.\n"
            f"Error: {previous_error}\n"
            "Fix the output and regenerate valid JSON only.\n"
        )

    return (
        "Create a PLC intermediate representation JSON with this exact top-level structure:\n"
        "{\n"
        '  "program_name": "ValidIdentifier",\n'
        '  "variables": [{"name": "Var1", "type": "BOOL|REAL|INT|DINT|TIME", "role": "input|output|internal"}],\n'
        '  "conditions": [{"id": "cond1", "type": "SIMPLE", "operands": [{"var": "Var1", "op": "GT|GE|LT|LE|EQ|NE", "value": 50}], "join": "AND|OR"}],\n'
        '  "logic": [{"if": "cond1", "then": {"set": "Var2", "to": true}}]\n'
        "}\n"
        "Rules:\n"
        "- JSON object only, no markdown, no prose.\n"
        "- Names must be valid identifiers ([A-Za-z_][A-Za-z0-9_]*).\n"
        "- logic[].if must be a single condition id (e.g., 'cond1'), never 'cond1 and cond2'.\n"
        "- If you need combined logic, put multiple operands in one condition and use join=AND/OR.\n"
        "- Logic may only assign to non-input variables.\n"
        "- Every referenced variable/condition must exist.\n"
        f"{error_block}\n"
        f"Natural language input:\n{nl_input}\n"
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


def _generate_text(nl_input: str, previous_error: str = "") -> str:
    _load_model_if_needed()
    assert _model is not None
    assert _tokenizer is not None

    user_prompt = _build_user_prompt(nl_input, previous_error=previous_error)
    full_prompt = _format_prompt(_tokenizer, user_prompt)

    inputs = _tokenizer(
        full_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )

    device = _get_model_device(_model)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
            use_cache=True,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return _tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _find_json_objects(text: str) -> list[str]:
    candidates: list[str] = []
    depth = 0
    start_index = -1
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char == "{":
            if depth == 0:
                start_index = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_index >= 0:
                    candidates.append(text[start_index : index + 1])
                    start_index = -1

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


def _is_identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(IDENTIFIER_PATTERN.fullmatch(value.strip()))


def _canonical_token(value: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", value.strip().lower())


def _resolve_condition_id(
    token: str,
    condition_map: Dict[str, Dict[str, Any]],
    ordered_condition_ids: list[str],
) -> Optional[str]:
    stripped = token.strip()
    if stripped in condition_map:
        return stripped

    canonical_lookup = {_canonical_token(key): key for key in condition_map}
    canonical_token = _canonical_token(stripped)
    if canonical_token in canonical_lookup:
        return canonical_lookup[canonical_token]

    # Handle common aliases produced by LLMs: cond1, cond_1, condition1...
    number_match = re.match(r"^(?:cond(?:ition)?_?)(\d+)$", canonical_token)
    if number_match:
        index = int(number_match.group(1)) - 1
        if 0 <= index < len(ordered_condition_ids):
            return ordered_condition_ids[index]

    return None


def _next_condition_id(existing_ids: set[str]) -> str:
    index = 1
    while True:
        candidate = f"cond_auto_{index}"
        if candidate not in existing_ids:
            return candidate
        index += 1


def _coerce_logic_ref_to_single_condition(ir_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize common LLM drift where rule["if"] is a compound reference such as:
    - "cond1 and cond2"
    - ["cond1", "cond2"] (+ optional rule-level join)
    into a single synthetic condition ID that fits the strict IR schema.
    """
    payload = deepcopy(ir_payload)
    conditions = payload.get("conditions")
    logic_rules = payload.get("logic")
    if not isinstance(conditions, list) or not isinstance(logic_rules, list):
        return payload

    condition_map: Dict[str, Dict[str, Any]] = {
        cond.get("id"): cond
        for cond in conditions
        if isinstance(cond, dict) and _is_identifier(cond.get("id"))
    }
    ordered_condition_ids = [
        cond.get("id")
        for cond in conditions
        if isinstance(cond, dict) and _is_identifier(cond.get("id"))
    ]
    existing_ids = set(condition_map.keys())

    for rule in logic_rules:
        if not isinstance(rule, dict):
            continue

        if_ref = rule.get("if")
        parsed_ids: list[str] = []
        parsed_join: Optional[str] = None

        if isinstance(if_ref, list):
            ids = [item for item in if_ref if _is_identifier(item)]
            if len(ids) >= 1 and len(ids) == len(if_ref):
                parsed_ids = [item.strip() for item in ids]
                join_candidate = str(rule.get("join", "AND")).upper()
                if join_candidate in {"AND", "OR"}:
                    parsed_join = join_candidate
        elif isinstance(if_ref, str):
            text_ref = if_ref.strip()
            if not _is_identifier(text_ref):
                # Normalize delimiters to capture variants like "(cond1 && cond2)".
                normalized_ref = text_ref.replace("&&", " and ").replace("||", " or ")
                normalized_ref = normalized_ref.replace("(", " ").replace(")", " ")
                pieces = re.split(r"\s+(and|or)\s+", normalized_ref, flags=re.IGNORECASE)
                # Expected: id, op, id, op, id...
                if len(pieces) >= 3 and len(pieces) % 2 == 1:
                    ids = [part.strip() for part in pieces[::2]]
                    joins = [part.strip().upper() for part in pieces[1::2]]
                    if all(_is_identifier(item) for item in ids) and len(set(joins)) == 1:
                        parsed_ids = ids
                        parsed_join = joins[0]
            else:
                # Simple single ref passed through as a list for resolution/fixing.
                parsed_ids = [text_ref]
                parsed_join = "AND"

        if not parsed_ids or parsed_join not in {"AND", "OR"}:
            # Keep original value; validation/retry loop will handle irrecoverable cases.
            rule.pop("join", None)
            continue

        resolved_ids: list[str] = []
        for parsed_id in parsed_ids:
            resolved = _resolve_condition_id(parsed_id, condition_map, ordered_condition_ids)
            if resolved is None:
                resolved_ids = []
                break
            resolved_ids.append(resolved)

        if not resolved_ids:
            rule.pop("join", None)
            continue

        # If resolution ended up with exactly one condition, normalize to single id.
        deduped_resolved_ids: list[str] = []
        for condition_id in resolved_ids:
            if condition_id not in deduped_resolved_ids:
                deduped_resolved_ids.append(condition_id)
        if len(deduped_resolved_ids) == 1:
            rule["if"] = deduped_resolved_ids[0]
            rule.pop("join", None)
            continue

        merged_operands: list[Dict[str, Any]] = []
        for condition_id in deduped_resolved_ids:
            source_operands = condition_map[condition_id].get("operands", [])
            if isinstance(source_operands, list):
                merged_operands.extend(deepcopy(source_operands))

        if not merged_operands:
            rule.pop("join", None)
            continue

        merged_id = _next_condition_id(existing_ids)
        existing_ids.add(merged_id)

        merged_condition: Dict[str, Any] = {
            "id": merged_id,
            "type": "SIMPLE",
            "operands": merged_operands,
            "join": parsed_join,
        }
        conditions.append(merged_condition)
        condition_map[merged_id] = merged_condition
        ordered_condition_ids.append(merged_id)

        rule["if"] = merged_id
        # "join" at rule level is not part of schema.
        rule.pop("join", None)

    return payload


def generate_ir_with_debug(nl_input: str) -> GenerationDebug:
    global _last_raw_output, _last_error

    cleaned_input = nl_input.strip()
    if not cleaned_input:
        raise ValueError("Input cannot be empty")

    _last_raw_output = ""
    _last_error = ""
    previous_error = ""

    for attempt in range(1, MAX_RETRIES + 1):
        raw_output = _generate_text(cleaned_input, previous_error=previous_error)
        _last_raw_output = raw_output

        try:
            json_payload = _extract_json_payload(raw_output)
            parsed = json.loads(json_payload)
            parsed = _coerce_logic_ref_to_single_condition(parsed)
            validated: PLCProgram = validate_ir(parsed)
            normalized = validated.model_dump(by_alias=True)

            return GenerationDebug(
                raw_output=raw_output,
                parsed_ir=normalized,
                validation_result=True,
                attempts=attempt,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as error:
            _last_error = str(error)
            previous_error = _last_error
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise IRGenerationError(
        f"IR generation failed after {MAX_RETRIES} retries. Last error: {_last_error}"
    )


def generate_ir(nl_input: str) -> Dict[str, Any]:
    """Generate and validate IR. Returns strict schema-compliant dict."""
    result = generate_ir_with_debug(nl_input)
    return result.parsed_ir
