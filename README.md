# Vendor Risk & Compliance Intelligence System

A TRUST-enhanced multi-agent enterprise reasoning framework for grounded cross-document vendor risk and compliance analysis using Retrieval-Augmented Generation (RAG), semantic retrieval, and explainable AI evaluation workflows.

---

## Overview

This project presents a multi-agent enterprise intelligence system capable of reasoning across heterogeneous enterprise knowledge sources including:

- Vendor contracts
- Compliance policies
- Financial knowledge summaries
- Enterprise risk indicators

The system integrates Retrieval-Augmented Generation (RAG), semantic vector retrieval, multi-agent orchestration, and TRUST-oriented evaluation workflows to improve enterprise explainability, transparency, and hallucination mitigation.

---

## Key Features

- Multi-agent enterprise reasoning architecture
- Retrieval-Augmented Generation (RAG)
- FAISS vector similarity search
- Financial wiki-generation pipeline
- TRUST-based evaluation framework
- LLM-as-a-Judge evaluation workflows
- Explainable JSON reasoning traces
- Streamlit frontend interface

---

## System Architecture

The architecture includes:

- Planner Agent
- Risk Agent
- Compliance Agent
- Financial Wiki Agent
- Final Synthesizer
- Validator Agent
- Critic Agent
- TRUST Evaluation Layer

---

## Technologies Used

- Python
- LangChain
- LlamaIndex
- OpenAI GPT-4o-mini
- OpenAI GPT-4.1-mini
- FAISS
- Streamlit
- JSON-based evaluation logging

---

## Project Structure

```text
app.py                         # Streamlit frontend
multi_agent_basic.py           # Multi-agent orchestration
rag_basic.py                   # RAG retrieval pipeline
build_financial_wiki.py        # CSV-to-wiki transformation
run_evaluation.py              # Evaluation runner
evaluation_summary.py          # Evaluation summaries
plot_multi_agent_metrics.py    # Evaluation graph generation
sample_questions.json          # Enterprise evaluation questions
```
## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/drawatdepaul/CapstoneProject.git
cd CapstoneProject

### 2. Create Virtual Environment
python -m venv venv

### 3. Activate Virtual Environment

venv\Scripts\activate

### 4. Install Dependencies
pip install -r requirements.txt

### 5. Configure OpenAI API Key

Create a .env file and add:

OPENAI_API_KEY=your_api_key_here

### 6. Run the Streamlit Application
streamlit run app.py