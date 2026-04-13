# Logic2PLC — AI-Powered PLC Code Generator

**Natural language → IEC 61131-3 Structured Text with deterministic validation and compilation.**

---

## 1. Demo Section

**Input (Natural Language):**
```text
Start motor when temperature > 50 and pressure < 20. Stop motor when emergency_stop is true.
```

**Output (IEC 61131-3 Structured Text):**
```pascal
PROGRAM MotorControl

VAR
    Temperature : REAL;
    Pressure : REAL;
    Emergency_Stop : BOOL;
    Motor : BOOL;
END_VAR

IF Temperature > 50 AND Pressure < 20 THEN
    Motor := TRUE;
ELSIF Emergency_Stop = TRUE THEN
    Motor := FALSE;
END_IF;
```

**Flowchart:**
Rendered automatically in the UI from the IR.

---

## 2. Problem Statement

PLC engineers spend time translating intent into safe, deterministic control logic. Today, this is hard because:
- Natural language is ambiguous and inconsistent.
- LLMs can hallucinate variables or unsafe logic.
- Traditional automation tools lack strong validation guarantees.

---

## 3. Solution Overview

Logic2PLC introduces a strict, IR-driven pipeline:
- The LLM is only a generator.
- The IR is the source of truth.
- Validation catches errors before compilation.
- The compiler is deterministic and reproducible.

---

## 4. Architecture

```mermaid
graph LR
    NL["Natural Language"] --> LLM["LLM Generator"]
    LLM --> IR["Structured IR (JSON)"]
    IR --> VAL["Validator"]
    VAL --> COMP["Deterministic Compiler"]
    COMP --> ST["IEC 61131-3 ST"]
    COMP --> FLOW["Flowchart"]
```

---

## 5. Key Features

- **IR-based architecture** for strict structural guarantees
- **Deterministic compiler** (IR → ST)
- **Safety validation** before compilation
- **Fine-tuned model** (QLoRA) for IR generation
- **MLflow evaluation** (base vs fine-tuned)
- **Streamlit UI** for interactive use

---

## 6. How It Works (Step-by-Step)

1. User provides a natural language description.
2. LLM generates a strict JSON IR.
3. Pydantic schema validates structure and types.
4. Validator checks semantic correctness and safety.
5. Deterministic compiler emits IEC 61131-3 ST.
6. Flowchart is generated from the IR.

---

## 7. Tech Stack

- Python
- Transformers
- PEFT (QLoRA)
- Streamlit
- MLflow

---

## 8. Evaluation & Metrics

Evaluation compares **base** vs **fine-tuned** models using MLflow. Key metrics include:
- `schema_valid_rate`
- `hallucination_score`
- `determinism_score`

Artifacts include raw IR, ST output, and failed case diagnostics.

---

## 9. Project Structure

```
logic2plc/
  agents/          # IR generation (LLM + LoRA)
  compiler/        # IR schema + deterministic ST compiler
  eval/            # Evaluation pipeline + metrics
  training/        # Dataset + fine-tuning
  ui/              # Streamlit app
  validator/       # IR validator
```

---

## 10. Installation

```bash
git clone <your-repo-url>
cd Logic2PLC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 11. Usage

**Run Streamlit UI:**
```bash
streamlit run logic2plc/ui/app.py
```

**Example input:**
```text
Enable pump when pressure < 12 and temperature < 80. Disable pump when pressure > 22.
```

---

## 12. Limitations

- LLM reasoning is still imperfect for complex logic.
- Dataset size is currently limited (early-phase scale).
- Hardware constraint: RTX 3050 (6GB) requires 4-bit quantization.

---

## 13. Future Work

- Expand and diversify the training dataset
- Explore stronger base models
- Improve UI and flowchart rendering
- Add deployment options (API + edge runtime)

---

## 14. License

MIT
