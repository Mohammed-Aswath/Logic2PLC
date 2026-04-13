from __future__ import annotations

import gc
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from streamlit.components.v1 import html
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Ensure absolute imports work when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from logic2plc.agents import ir_generator
from logic2plc.compiler.iec_compiler import compile_to_st
from logic2plc.compiler.ir_schema import validate_ir
from logic2plc.validator.ir_validator import validate_ir_program


OP_SYMBOLS = {
    "GT": ">",
    "GE": ">=",
    "LT": "<",
    "LE": "<=",
    "EQ": "=",
    "NE": "<>",
}

EXAMPLE_INPUTS = {
    "Simple Logic": "Turn motor on when temperature > 50 and turn motor off when temperature <= 45",
    "With Safety": (
        "Start pump when pressure < 12 and temperature < 80, "
        "stop pump when pressure > 22 or emergency_stop is true"
    ),
    "With Timer": (
        "Turn conveyor on when start_button is true for 5 seconds, "
        "and turn conveyor off when stop_button is true"
    ),
}


def _reset_generator_resources() -> None:
    current_model = getattr(ir_generator, "_model", None)
    current_tokenizer = getattr(ir_generator, "_tokenizer", None)
    ir_generator.set_model_resources(None, None)
    if current_model is not None:
        del current_model
    if current_tokenizer is not None:
        del current_tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_base_model_resources() -> Tuple[Any, Any]:
    model_name = getattr(ir_generator, "MODEL_NAME", "deepseek-ai/deepseek-coder-6.7b-instruct")

    if torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


@st.cache_resource(show_spinner=False)
def warmup_generator(model_mode: str) -> Dict[str, Any]:
    """
    Cache selected model resources for Streamlit and inject them into ir_generator.
    """
    try:
        _reset_generator_resources()
        if model_mode == "Fine-tuned":
            ir_generator._load_model_if_needed()  # noqa: SLF001 - intentional reuse of existing loader
        else:
            base_model, base_tokenizer = _load_base_model_resources()
            ir_generator.set_model_resources(base_model, base_tokenizer)
        return {"ok": True, "error": ""}
    except Exception as error:  # pragma: no cover (UI runtime path)
        return {"ok": False, "error": str(error)}


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return value
    return str(value)


def _humanize_identifier(name: Any) -> str:
    if not isinstance(name, str):
        return str(name)
    value = name.replace("_", " ")
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value.title() if value else name


def _condition_to_text(condition: Dict[str, Any]) -> str:
    operands: List[Dict[str, Any]] = condition.get("operands", [])
    join = condition.get("join", "AND")
    join_symbol = " AND " if str(join).upper() == "AND" else " OR "

    parts = []
    for operand in operands:
        var_name = operand.get("var", "?")
        op = OP_SYMBOLS.get(str(operand.get("op", "")).upper(), str(operand.get("op", "?")))
        value = _format_value(operand.get("value"))
        parts.append(f"{_humanize_identifier(var_name)} {op} {value}")

    return join_symbol.join(parts) if parts else condition.get("id", "condition")


def ir_to_mermaid(ir_data: Dict[str, Any]) -> str:
    condition_lookup = {
        condition.get("id"): _condition_to_text(condition)
        for condition in ir_data.get("conditions", [])
        if isinstance(condition, dict)
    }

    lines = ["flowchart TD", "    A([Start])"]

    logic_rules = ir_data.get("logic", [])
    if not logic_rules:
        lines.append("    A --> Z([End])")
        return "\n".join(lines)

    for index, rule in enumerate(logic_rules, start=1):
        cond_id = rule.get("if", f"cond_{index}")
        cond_text = condition_lookup.get(cond_id, str(cond_id))
        condition_node = f"C{index}"
        action_node = f"ACT{index}"

        then_block = rule.get("then", {})
        set_var = then_block.get("set", "?")
        set_val = _format_value(then_block.get("to", "?"))

        if index == 1:
            lines.append(f"    A --> {condition_node}")
        else:
            prev_condition = f"C{index - 1}"
            lines.append(f"    {prev_condition} -- No --> {condition_node}")

        lines.append(f'    {condition_node}{{"{cond_text}"}}')
        lines.append(f"    {condition_node} -- Yes --> {action_node}")
        lines.append(f'    {action_node}["{_humanize_identifier(set_var)} := {set_val}"]')

        if index < len(logic_rules):
            next_condition = f"C{index + 1}"
            lines.append(f"    {action_node} --> {next_condition}")
        else:
            lines.append(f"    {action_node} --> Z([End])")
            lines.append(f"    {condition_node} -- No --> Z")

    return "\n".join(lines)


def _estimate_mermaid_height(mermaid_code: str) -> int:
    line_count = max(1, mermaid_code.count("\n") + 1)
    return min(800, max(500, 260 + (line_count * 18)))


def render_mermaid(mermaid_code: str) -> None:
    safe_mermaid_code = json.dumps(mermaid_code)
    height = _estimate_mermaid_height(mermaid_code)
    html_code = f"""
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
        <style>
            body {{
                margin: 0;
                padding: 0;
                background: transparent;
            }}
            #mermaid-root {{
                width: 100%;
                overflow: auto;
                padding: 8px;
            }}
        </style>
    </head>
    <body>
        <div id="mermaid-root"></div>
        <script>
            const code = {safe_mermaid_code};
            mermaid.initialize({{
                startOnLoad: false,
                theme: "dark"
            }});

            const root = document.getElementById("mermaid-root");
            const container = document.createElement("pre");
            container.className = "mermaid";
            container.textContent = code;
            root.appendChild(container);

            mermaid.run({{ querySelector: ".mermaid" }});
        </script>
    </body>
    </html>
    """
    html(html_code, height=height, scrolling=True)


def run_pipeline_with_progress(input_text: str) -> Dict[str, Any]:
    cleaned_input = input_text.strip()
    if not cleaned_input:
        raise ValueError("Input cannot be empty")

    with st.status("Running NL → IR → Validation → ST", expanded=True) as status:
        progress_bar = st.progress(0)

        status.write("Parsing input...")
        progress_bar.progress(10)

        status.write("IR Generation...")
        ir_data = ir_generator.generate_ir(cleaned_input)
        progress_bar.progress(55)

        status.write("Validation...")
        validation = validate_ir_program(ir_data)
        progress_bar.progress(80)

        st_code = ""
        mermaid_code = ""
        if validation["valid"]:
            status.write("Compilation...")
            program = validate_ir(ir_data)
            st_code = compile_to_st(program)
            mermaid_code = ir_to_mermaid(ir_data)
        progress_bar.progress(100)
        status.update(label="Pipeline completed", state="complete", expanded=False)

    return {
        "ir": ir_data,
        "validation": validation,
        "st_code": st_code,
        "mermaid_code": mermaid_code,
    }


def main() -> None:
    st.set_page_config(page_title="Logic2PLC", layout="wide")
    st.title("Logic2PLC — AI PLC Code Generator")
    if "nl_input_text" not in st.session_state:
        st.session_state["nl_input_text"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "active_model_mode" not in st.session_state:
        st.session_state["active_model_mode"] = None

    with st.container():
        top_col_left, top_col_right = st.columns([2, 1])
        with top_col_left:
            st.caption("Natural Language → IR → Validation → IEC 61131-3 ST")
        with top_col_right:
            model_mode = st.selectbox(
                "Model",
                ["Fine-tuned", "Base model"],
                index=0,
                help="Switch between your LoRA-adapted model and the base DeepSeek model.",
            )

    if st.session_state["active_model_mode"] != model_mode:
        st.cache_resource.clear()
        _reset_generator_resources()
        st.session_state["active_model_mode"] = model_mode
        st.session_state["last_result"] = None

    with st.spinner(f"Loading {model_mode} model..."):
        load_status = warmup_generator(model_mode)
    if not load_status["ok"]:
        st.error(f"Model load failed: {load_status['error']}")
        st.stop()

    with st.container():
        st.subheader("Input")
        sample_col_1, sample_col_2, sample_col_3 = st.columns(3)
        if sample_col_1.button("Simple Logic", use_container_width=True):
            st.session_state["nl_input_text"] = EXAMPLE_INPUTS["Simple Logic"]
        if sample_col_2.button("With Safety", use_container_width=True):
            st.session_state["nl_input_text"] = EXAMPLE_INPUTS["With Safety"]
        if sample_col_3.button("With Timer", use_container_width=True):
            st.session_state["nl_input_text"] = EXAMPLE_INPUTS["With Timer"]

        input_text = st.text_area(
            "Describe your control logic",
            key="nl_input_text",
            height=150,
            placeholder=(
                "Example: Start motor when temperature > 50 and pressure < 20. "
                "Stop motor when emergency_stop is true."
            ),
        )
        generate_clicked = st.button("Generate", type="primary", use_container_width=True)

    if generate_clicked:
        if not input_text.strip():
            st.warning("Please enter a control logic description.")
        else:
            try:
                st.session_state["last_result"] = run_pipeline_with_progress(input_text)
            except Exception as error:  # pragma: no cover (UI runtime path)
                st.error(f"Pipeline error: {error}")
                last_error = ir_generator.get_last_error()
                last_raw = ir_generator.get_last_raw_output()
                if last_error or last_raw:
                    with st.expander("IR Generation Debug", expanded=False):
                        if last_error:
                            st.write("Last generation error:")
                            st.code(last_error)
                        if last_raw:
                            st.write("Last raw model output:")
                            st.code(last_raw)

    result: Optional[Dict[str, Any]] = st.session_state.get("last_result")
    if result is None:
        return

    validation = result["validation"]
    tab_code, tab_flowchart, tab_ir, tab_validation = st.tabs(
        ["Code", "Flowchart", "IR", "Validation"]
    )

    with tab_code:
        if validation["valid"]:
            st.code(result["st_code"], language="pascal")
            st.download_button(
                "Download .st",
                data=result["st_code"],
                file_name=f"{result['ir'].get('program_name', 'program')}.st",
                mime="text/plain",
                use_container_width=True,
            )
        else:
            st.info("Code is not available because validation failed.")

    with tab_flowchart:
        if validation["valid"] and result["mermaid_code"]:
            try:
                render_mermaid(result["mermaid_code"])
            except Exception:
                st.error("Failed to render flowchart")
        else:
            st.info("Flowchart is not available because validation failed.")

    with tab_ir:
        st.json(result["ir"])

    with tab_validation:
        if validation["valid"] and not validation["warnings"]:
            st.success("Validation passed with no issues.")
        elif validation["valid"]:
            st.success("Validation passed.")

        if validation["warnings"]:
            for warning_msg in validation["warnings"]:
                st.warning(warning_msg)

        if validation["errors"]:
            for error_msg in validation["errors"]:
                st.error(error_msg)

    with st.expander("Raw IR JSON String"):
        st.code(json.dumps(result["ir"], indent=2), language="json")


if __name__ == "__main__":
    main()
