# Precision Oncology Multi-Agent Framework (PathPCNet + LangGraph)

An evidence-grounded, multi-agent AI system for cancer drug response prediction, explainability (XAI), and autonomous literature conflict detection.

---

## 1. Quick Start & Configuration

Configuration is managed centrally via **`config.yaml`** and/or **`.env`** (with an **`example.env`** template provided).

### A. Configuration File (`config.yaml`)
```yaml
llm:
  # Provider: 'ollama' (default) or 'gemini'
  provider: "ollama"
  temperature: 0.2

  ollama:
    base_url: "http://localhost:11434"
    model: "llama3.2:1b"

  gemini:
    model: "gemini-1.5-flash"
    api_key: ""  # Set here or via GEMINI_API_KEY in .env

runtime:
  # Verbose mode: When true, prints LLM prompts and agent responses to terminal
  # Default: false
  verbose: false
```

### B. Environment Variables (`.env` / `example.env`)
You can copy `example.env` to `.env`:
```bash
cp example.env .env
```
Key environment variables:
- `LLM_PROVIDER`: `ollama` or `gemini`
- `OLLAMA_MODEL`: `llama3.2:1b`
- `GEMINI_API_KEY`: Your Google Gemini API Key
- `VERBOSE`: `false` (default) or `true`

---

## 2. Verbose Terminal Logging

By default, **`verbose: false`** keeps terminal output clean. When set to **`true`**, every LLM invocation prints:
1. **The complete Prompt / Input Messages** (System prompt, Human query, few-shot examples).
2. **The Agent / Model Response** returned by the LLM.

### Enabling Verbose Mode:
- **In `config.yaml`**: set `runtime.verbose: true`
- **In `.env`**: set `VERBOSE=true`
- **In CLI**: add `--verbose` flag:
  ```bash
  python cli.py --query "Is Becker resistant to Docetaxel?" --verbose
  ```
- **In UI**: toggle "Verbose LLM Terminal Logging" under Engine Settings in the sidebar.

---

## 3. Running the System

### Streamlit ChatGPT-Style Web UI
```bash
streamlit run ui.py
```
- Multi-session chat history on the left sidebar.
- Interactive multi-omics explanations and recommended drug ranking cards.
- Live Engine Settings to dynamically switch providers (Local Ollama / Gemini API) and toggle Verbose logging.

### Interactive CLI
```bash
# Single prediction
python cli.py --query "How does SW1573 respond to Lapatinib?"

# Drug recommendation
python cli.py --query "Recommend a drug for NCI-H1993"

# Comparative analysis with verbose logging
python cli.py --query "Compare response of NCI-H1993 to Savolitinib and WIKI4" --verbose

# Interactive terminal chat
python cli.py --interactive
```

### Automated Benchmark Evaluation
```bash
# Run representative benchmark queries
python benchmark/evaluator.py --representative

# Run with verbose LLM logging
python benchmark/evaluator.py --representative --verbose
```
