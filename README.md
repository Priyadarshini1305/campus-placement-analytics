# Agentic Campus Placement Analytics

## Setup
```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b        # or llama3.1:8b (then change the model name in the sidebar)
python make_sample_data.py    # creates placement_sample.csv
streamlit run app.py
```

## Files
- `agent.py`  – LangGraph workflow: Orchestrator -> SQL/Python Programmer -> Executor -> Inspector (self-correct loop, max 3) -> Explainer; plus Stats and ML tool nodes
- `tools.py`  – deterministic stats (Mann-Whitney / chi-square) and ML (random forest + permutation importance)
- `app.py`    – Streamlit UI: upload, chat, charts, single-student prediction
- `make_sample_data.py` – synthetic dataset

## Notes
- The generated-Python sandbox is a simple filter (blocks imports/file/system access). Fine for local use, not for a public deployment.
- Salary columns are excluded from placement-prediction features to avoid target leakage.
- To use MySQL instead of SQLite, replace the sqlite3 block in `executor_node` with a SQLAlchemy connection.
