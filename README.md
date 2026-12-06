# Data Agent: Local Multi-Agent ETL and Analytics Pipeline

A multi-agent system built with **LangGraph** that extracts data from APIs, cleans it, loads it into **PostgreSQL**, and answers questions about it in plain English. An LLM orchestrator decides which agent runs next. Everything runs locally with **Ollama**, so your data never leaves your machine.

## What it does

You give one request in plain language:

> "Use the links in links.csv from the sandbox input folder, extract the data, clean it, load it into the database, and tell me which category has the highest rating."

The orchestrator breaks that into steps, calls one agent at a time, and reads each agent's summary to decide what to do next.

## Architecture

### Orchestrator
![Orchestrator architecture](Images/Orchestrator_Agent_Graph.png)

The orchestrator keeps no file lists. It carries a short summary of each finished task. Each agent scans its own folders and finds its own files. The orchestrator only passes guidance as text, such as "clean the files in custom_name".

### Extractor
![Extractor architecture](Images/Extract_Agent_Graph.png)

Finds API links in the request or a links file, checks they are secure, calls them with retries, and saves each response as a CSV.

### Transformer
![Transformer architecture](Images/Transforming_Agent_Graph.png)

Scans a folder and cleans each CSV with deterministic rules: placeholders to NaN, type fixes, spelling normalisation, invalid values, duplicates, and missing values. A row-loss guard skips any step that removes too many rows.

### Loader
![Loader architecture](Images/Loader_Agent_Graph.png)

Creates PostgreSQL tables from the CSV columns and inserts the rows in parameterised batches, with retries per file.

### SQL Analyst
![SQL Analyst architecture](Images/sql_analyst_graph.png)

Turns a question into SQL, checks it is safe with a judge step, runs it read-only, and explains the result.

## Design decisions

- **Deterministic cleaning instead of LLM-written code.** The first version let the LLM write pandas code, which was unreliable with a small local model.
- **LLM output is validated in code.** File names must exist, URLs must parse, names are sanitised, agent names come from an allowed list.
- **Guards instead of trusting prompts.** Retry caps, an orchestrator step cap, and read-only SQL.
- **Memory-aware.** Files are sampled on scan, loaded when selected, and freed after saving.
- **Safe by default.** https and public hosts only, folders resolved inside the sandbox, parameterised inserts.

## Problems I solved

| Problem | Cause | Fix |
|---|---|---|
| Orchestrator kept re-running the same agent | A small model ignored "never repeat a step" | Reasoning before the verdict, a "Request status" line in each summary, a step cap |
| Same result repeated hundreds of times in state | The `add` reducer appended the whole list on every merge | Plain list fields |
| SQL Analyst crashed on start | State fields had no defaults | A default on every field |
| Syntax error in generated SQL | The LLM wrapped SQL in markdown fences | Strip fences before executing |
| State validation crash after a failed query | `None` stored in a string field | Always store a string |

## Setup

```bash
git clone <your-repo-url>
cd <project-folder>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Install [Ollama](https://ollama.com) and run `ollama pull <model-name>`
2. Start PostgreSQL and set the connection details in `database.py`
3. Create the folders `sandbox/input`, `sandbox/extracted`, `sandbox/cleaned`

## Usage

```bash
python main.py
```

Example requests:

- `Extract the data from https://api.example.com/items and save it as items`
- `Clean the file named sales in the sandbox input folder`
- `Load the cleaned files into the database`
- `What tables are stored in the database?`

## Project structure

```
project/
├── main.py
├── database.py
├── utils/
│   ├── llm.py
│   └── database.py
├── sandbox/
└── agents/
    ├── orchestrator/
    ├── extractor/
    ├── transformer/
    ├── loader/
    └── sql_analyst/
```

Each agent has `config.py`, `schema.py`, `nodes.py` and `graph.py`.

## Limitations

- Small local models can still misjudge the next step or return malformed output. Guards limit the damage.
- Cleaning rules are heuristics based on column names and fixed thresholds.
- Loading replaces any existing PostgreSQL table with the same name.