# 🤖 AgentML - Autonomous Machine Learning Pipeline

> An intelligent, LLM-powered system that automates the entire machine learning workflow from data cleaning to model deployment.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-orange.svg)](https://ollama.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Vision

AgentML eliminates the manual, repetitive work in machine learning pipelines by using Large Language Models as autonomous agents. Simply provide your data and problem statement - the system handles everything from data cleaning to hyperparameter tuning.

## ✨ Key Features

- **🧠 Fully Autonomous**: LLM-driven decision making at each pipeline stage
- **🔄 Self-Correcting**: Built-in retry loops for iterative model improvement
- **🏠 Privacy-First**: Runs entirely locally using Ollama (no cloud APIs)
- **📊 Comprehensive**: Handles data prep, EDA, feature engineering, modeling, and reporting
- **🔍 Transparent**: Detailed logging at every step for full explainability

## 🏗️ Architecture

```mermaid
graph TD
    A[Raw Data + Problem Statement] --> B[Data Preparation Agent]
    B --> C[EDA Agent]
    C --> D[Feature Engineering Agent]
    D --> E[Model Building Agent]
    E --> F{Evaluation}
    F -->|Metrics Not Met| E
    F -->|Metrics Met| G[Fine-Tuning Agent]
    G --> H[Final Report Generator]
    H --> I[Comprehensive ML Report]
```

### Multi-Agent System
Each node is an autonomous agent powered by **Qwen2.5 7B** via Ollama, making intelligent decisions based on data characteristics.

## 🛠️ Tech Stack

**Framework**: LangGraph + LangChain  
**LLM**: Qwen2.5 7B (Local via Ollama)  
**ML Libraries**: scikit-learn, pandas, numpy  
**Orchestration**: Custom ReAct agents with tool calling

## 📦 Installation

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull the model
ollama pull qwen2.5:7b

# 3. Clone repository
git clone https://github.com/yourusername/AgentML.git
cd AgentML

# 4. Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

```python
from main import run_pipeline

# Define your ML problem
initial_state = {
    "data_file_path": "data/raw/customer_data.csv",
    "problem_statement": "Predict customer churn",
    "prediction_type": "classification",
    "target_label": "churn",
    "expected_metrics": {"recall": 0.85, "f1": 0.80}
}

# Run autonomous pipeline
result = run_pipeline(initial_state)

# Get your report
print(f"Report generated: {result['final_report_path']}")
```

## 📊 Current Progress

### ✅ Completed (Phase 1)
- **Data Preparation Agent**: Fully functional autonomous data cleaning
  - Intelligent column name standardization
  - Context-aware missing value imputation
  - Smart outlier detection and treatment
  - Safe custom Python code execution
- **ReAct Loop Implementation**: Manual loop for full DataFrame flow control
- **Tool System**: 4 robust, tested data cleaning tools

### 🚧 In Development
- EDA Agent with automated visualization
- Feature Engineering Agent
- Model Building Agent with multi-algorithm testing
- Hyperparameter Tuning Agent
- Report Generation System

### 📋 Planned
- Neural network support
- Time series handling
- Model explainability (SHAP/LIME)
- Web UI
- Deployment script generation

## 🎓 What Makes This Unique?

1. **True Autonomy**: Not just automation - the LLM *understands* your data and makes informed decisions
2. **Local-First**: No API costs, no data leaving your machine
3. **Production-Ready Design**: Proper state management, error handling, and logging
4. **Learns from Failures**: Retry mechanism allows the system to improve iteratively

## 🔬 Example: Data Preparation Agent in Action

The agent autonomously:
1. Analyzes data statistics, dtypes, and distributions
2. Identifies issues (messy column names, missing values, outliers)
3. Decides which tools to use and in what order
4. Executes cleaning operations
5. Validates results and proceeds to next stage

**Input**: Messy CSV with special characters in column names, 20% missing values, outliers  
**Output**: Clean, ML-ready dataset with detailed transformation log

## 📝 State Management

```python
class AgentState(TypedDict):
    # User Inputs
    data_file_path: str
    problem_statement: str
    target_label: str
    
    # Pipeline Artifacts
    cleaned_data_path: str
    best_model_path: str
    final_report_path: str
    
    # Evaluation & Retry Logic
    current_metrics: dict
    retry_count: int
    should_retry: bool
    
    # Complete Logging
    data_preparation_log_path: str
    # ... all other stage logs
```

## 🧪 Testing

```bash
# Test data preparation agent
python test_data_preparation_node.py

# Run end-to-end pipeline (coming soon)
python test_pipeline.py
```

## 🤝 Contributing

This is an active research project. Contributions welcome in:
- Prompt engineering for better LLM decision-making
- Additional ML algorithms
- Performance optimization
- Documentation improvements

## 📚 Documentation

For detailed architecture, design decisions, and technical challenges, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)

## 🎯 Use Cases

- **Data Scientists**: Automate repetitive preprocessing tasks
- **ML Engineers**: Rapid prototyping and baseline model generation
- **Students**: Learn ML pipeline best practices through transparent logging
- **Researchers**: Experiment with agentic ML workflows

## ⚠️ Limitations

- Currently optimized for tabular data (CSV/Excel)
- 7B model has limitations vs cloud-based larger models
- Best for datasets under 100k rows (performance consideration)

## 📜 License

MIT License - feel free to use, modify, and distribute

## 🙏 Acknowledgments

Built with:
- [LangGraph](https://github.com/langchain-ai/langgraph) - Multi-agent orchestration
- [Ollama](https://ollama.ai/) - Local LLM serving
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) - Open-source LLM

---

**⭐ Star this repo if you find it interesting!**

*Building the future of autonomous ML, one agent at a time.*
