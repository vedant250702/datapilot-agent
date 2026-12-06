# DataPilot: Local Multi-Agent ETL and Analytics Pipeline

> Ask in plain English. DataPilot extracts, cleans, loads and analyses your data, privately on your own machine.

DataPilot is a multi-agent system built with **LangGraph** that extracts data from APIs, cleans it, loads it into **PostgreSQL**, and answers questions about it in plain English. An LLM orchestrator decides which agent runs next. Everything runs locally with **Ollama**, so your data never leaves your machine.

## What it does

You give one request in plain language:

> "Use the links in links.csv from the sandbox input folder, extract the data, clean it, load it into the database, and tell me which category has the highest rating."

The orchestrator breaks that into steps, calls one agent at a time, and reads each agent's summary to decide what to do next. When the request is fully answered, it stops and writes a final report.

## Architecture

### Orchestrator
![Orchestrator architecture](Images/Orchestrator_Agent_Graph.png)

The orchestrator keeps no file lists. After every agent finishes, it stores a short summary of what was done, including folders, files and tables. A decision step compares the user's request with the latest result, then either picks the next agent and writes guidance for it, or finishes. Each agent scans its own folders and finds its own files, so the orchestrator only passes guidance as text, such as "clean the files in custom_name". A step cap stops any runaway loop.

### Extractor
![Extractor architecture](Images/Extract_Agent_Graph.png)

Finds API links in the request or in a links file, checks they are secure (https, public host), calls them with retries per link, and saves each response as a CSV in the extracted folder.

### Transformer
![Transformer architecture](Images/Transforming_Agent_Graph.png)

Works out which folder the request points to, scans it, and cleans each CSV with deterministic rules: placeholders to NaN, type fixes, spelling normalisation, invalid values, duplicates, and missing values (median or mode fill, or the column is dropped when too many values are null). A row-loss guard skips any step that removes too many rows. Cleaned files are saved as `clean_*.csv`.

### Loader
![Loader architecture](Images/Loader_Agent_Graph.png)

Finds the cleaned CSVs, creates PostgreSQL tables from their columns and types, and inserts the rows in parameterised batches, with retries per file.

### SQL Analyst
![SQL Analyst architecture](Images/sql_analyst_graph.png)

Turns a question into SQL, checks it is safe with a judge step, runs it read-only, and explains the result in plain language.

## Design decisions

- **Deterministic cleaning instead of LLM-written code.** The first version let the LLM write pandas code, which was unreliable with a small local model. The LLM now makes small decisions and tested functions do the work.
- **LLM output is validated in code.** File names must exist, URLs must parse, names are sanitised, and agent names come from an allowed list.
- **Guards instead of trusting prompts.** Retry caps per item, an orchestrator step cap, and read-only SQL.
- **Memory-aware.** Files are sampled on scan, loaded when selected, and freed after saving.
- **Safe by default.** Links must be https and point to public hosts, folders are resolved inside the sandbox only, and inserts are parameterised.

## Problems I solved

| Problem | Cause | Fix |
|---|---|---|
| Orchestrator kept re-running the same agent | A small model ignored "never repeat a step" | Reasoning before the verdict, a "Request status" line in each summary, and a step cap |
| Same result repeated hundreds of times in state | The `add` reducer appended the whole list on every merge | Plain list fields |
| SQL Analyst crashed on start | State fields had no defaults | A default on every field |
| Syntax error in generated SQL | The LLM wrapped SQL in markdown fences | Strip fences before executing |
| State validation crash after a failed query | `None` stored in a string field | Always store a string, including on errors |

## Setup

Requires [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and PostgreSQL.

```bash
git clone <your-repo-url>
cd datapilot
uv sync
```

1. Pull your model: `ollama pull <model-name>`
2. Start PostgreSQL and set the connection details in `utils/database.py`
3. Create the folders `sandbox/input`, `sandbox/extracted` and `sandbox/cleaned`

## Usage

```bash
uv run python main.py
```

Run it from the project root. Example requests:

- `Extract the data from https://api.example.com/items and save it as items`
- `Clean the file named sales in the sandbox input folder`
- `Load the cleaned files into the database`
- `What tables are stored in the database?`
- `Use the links in links.csv from the sandbox input folder, extract, clean and load them, then tell me which category has the highest rating`

## Project structure

```
datapilot/
├── main.py
├── pyproject.toml
├── uv.lock
├── Images/
├── utils/
│   ├── llm.py
│   └── database.py
├── sandbox/
│   ├── input/
│   ├── extracted/
│   └── cleaned/
└── agents/
    ├── orchestrator/
    ├── extractor/
    ├── transformer/
    ├── loader/
    └── sql_analyst/
```

Each agent has `config.py`, `schema.py`, `nodes.py` and `graph.py`.

## Roadmap

- Deep transformation agent: the LLM chooses from tested cleaning tools for ambiguous cases, such as a rating stored as `(4.9`
- Automated tests for the cleaning steps
- A demo section with before and after screenshots

## Limitations

- Small local models can still misjudge the next step or return malformed output. Guards limit the damage but do not remove it.
- Cleaning rules are heuristics based on column names and fixed thresholds.
- Loading replaces any existing PostgreSQL table with the same name.