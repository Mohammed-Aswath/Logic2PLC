# 🤖 AI-Powered IEC 61131-3 Code Generator

A **Streamlit-based app** that converts **natural language control logic** into **IEC 61131-3 Structured Text (ST) code** and **flowcharts**.  
Designed for PLC programmers and automation engineers to accelerate development with AI assistance.  

---

## 🎯 Problem Statement

**Challenge:** PLC programmers and automation engineers spend significant time writing IEC 61131-3 Structured Text code manually, which is time-consuming and error-prone. The learning curve is steep, and translating complex control logic from specifications into PLC code requires deep domain expertise.V
V
**Solution:** This AI-powered application bridges the gap between natural language descriptions and production-ready IEC 61131-3 code. Users can:
- Describe control logic in simple English
- Get instant IEC 61131-3 Structured Text code generation
- Visualize logic with automatic flowchart generation
- Validate code against safety standards and best practices
- Refine code with automatic suggestions for optimization and safety interlocks

This accelerates PLC development cycles, reduces errors, and makes automation programming accessible to a broader audience.

---

## ✨ Features

- 🔧 **Generate PLC Code** – Natural language → IEC 61131-3 Structured Text  
- 📊 **Generate Flowcharts** – Mermaid diagrams of control logic  
- ⚡ **Clarification Agent** – Automatically asks questions when inputs are ambiguous  
- ✅ **Code Validator** – Checks syntax, conventions, and best practices  
- 🔧 **Code Refiner** – Add safety interlocks, optimize performance, or improve readability  
- 💾 **Download Support** – Save generated PLC code as `.st` files  
- 🖥️ **Session Context** – Maintains conversation history and clarifications  
- 🎤 **Speech-to-Text Input** – Optional hands-free natural language input  

---

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io/)** – Web UI framework  
- **[Phi Agents](https://github.com/phi-agent/phi)** – AI agent orchestration  
- **[Groq](https://groq.com/)** – LLM inference engine (fast API calls)  
- **[DuckDuckGo API](https://duckduckgo.com/)** – Knowledge lookup for safety standards  
- **[Python 3.8+](https://www.python.org/)** – Core language  

---

## 📂 Project Structure

```
ABB_Hackathon/
├── main.py                 # Entry point - Main Streamlit app
├── restapp.py              # REST API server (optional)
├── agents.py               # AI agent definitions (PLC expert, clarifier, validator, etc.)
├── handlers.py             # Request handlers for code generation and validation
├── plc_session.py          # Session state management for multi-turn conversations
├── plc_config.py           # Configuration and constants
├── audio_processor.py       # Speech-to-text processing
├── kb_loader.py            # Knowledge base loader for safety standards
├── utils.py                # Utility functions (preprocessing, validation, etc.)
├── test.py                 # Unit tests
├── requirements.txt        # Python dependencies
├── kb/                     # Knowledge base directory
│   ├── alarm.st            # Example alarm handling code
│   ├── hysteresis.st       # Example hysteresis logic
│   ├── safety.md           # Safety standards documentation
│   └── syntax.md           # IEC 61131-3 syntax reference
└── README.md               # This file
```

---

## ⚙️ Prerequisites & Installation

### System Requirements
- **Python**: 3.8 or higher
- **OS**: Windows, macOS, or Linux
- **Internet**: Required for Groq API and knowledge lookup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Roobiii/ABB_Hackathon.git
cd ABB_Hackathon
```

### Step 2: Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Installed Packages:**
- `streamlit>=1.28.0` – Web UI framework
- `python-dotenv>=1.0.0` – Environment variable management
- `phidata>=2.0.0` – AI agent framework
- `groq>=0.4.0` – Groq LLM API client
- `speechrecognition>=3.10.0` – Speech-to-text
- `streamlit-webrtc>=0.47.0` – WebRTC for speech input
- `av>=10.0.0` – Audio/video processing
- `requests>=2.31.0` – HTTP client
- `numpy>=1.24.0` – Numerical computing
- `pandas>=2.0.0` – Data manipulation
- `duckduckgo-search>=5.3.0` – Search API

### Step 4: Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Windows (Command Prompt)
copy template.env .env

# macOS/Linux
cp template.env .env
```

Or create it manually with:

```
GROQ_API_KEY=your_groq_api_key_here
```

**Get Groq API Key:**
1. Visit [Groq Console](https://console.groq.com/)
2. Sign up or log in
3. Create an API key
4. Copy it to your `.env` file

---

## ▶️ How to Run

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501/`

**Features available in the UI:**
- Natural language input for PLC code
- Real-time code generation
- Flowchart visualization
- Code validation and refinement
- Project export
- Session history

### Option 2: REST API Server

```bash
python restapp.py
```

The API will run on `http://localhost:5000/`

**Available Endpoints:**
- `POST /generate-code` – Generate IEC 61131-3 code
- `POST /generate-flowchart` – Generate flowchart
- `POST /validate` – Validate existing code
- `POST /refine` – Refine and optimize code

### Option 3: Command-Line Interface

```bash
python test.py
```

For direct agent testing and debugging.

---

## 📊 Example Usage

### Input (Natural Language)

```
Turn ON motor when temperature exceeds 50°C and pressure is below 100 bar. 
Turn OFF when temperature drops below 45°C. 
Add a timeout safeguard - if motor runs for more than 1 hour, shut it down.
```

### Generated IEC 61131-3 Code

```
VAR
    Temperature_Sensor : REAL;
    Pressure_Sensor : REAL;
    Motor_Start : BOOL;
    Motor_Runtime : TIME;
    MAX_RUNTIME : TIME := T#1h;
END_VAR

IF Temperature_Sensor > 50.0 AND Pressure_Sensor < 100.0 THEN
    Motor_Start := TRUE;
    Motor_Runtime := Motor_Runtime + T#1s;
ELSIF Temperature_Sensor < 45.0 OR Motor_Runtime >= MAX_RUNTIME THEN
    Motor_Start := FALSE;
    Motor_Runtime := T#0s;
END_IF;
```

### Generated Flowchart

```
flowchart TD
    A([Start]) --> B{Temp > 50°C AND Pressure < 100?}
    B -- Yes --> C[Turn ON Motor]
    B -- No --> D{Temp < 45°C OR Runtime > 1h?}
    D -- Yes --> E[Turn OFF Motor & Reset Timer]
    D -- No --> F[Keep Current State]
    C --> F
    E --> F
    F --> A
```

---

## 🔧 Configuration

Advanced settings can be modified in `plc_config.py`:

```python
DEFAULT_MODEL = "mixtral-8x7b-32768"  # Groq model
MAX_TOKENS = 2048                     # Response length limit
TEMPERATURE = 0.7                     # Creativity level (0-1)
```

---

## 🛡️ Safety & Best Practices

The validator checks for:
- ✅ Proper variable declarations
- ✅ Safety interlocks
- ✅ Timeout protections
- ✅ Data type consistency
- ✅ IEC 61131-3 syntax compliance

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push to the branch
5. Submit a Pull Request

---

## 📞 Support

For issues, questions, or suggestions, please open a GitHub issue or contact the development team.
    F --> G([End])

🧑‍💻 Contributing

Contributions are welcome! Please fork the repo and submit a PR.

📜 License

This project is licensed under the MIT License.


---