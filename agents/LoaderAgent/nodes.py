import os, re, sys, glob
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.llm import get_LLM
from utils.database import DatabaseUtils                         # adjust the import path to your project
from agents.LoaderAgent.config import SANDBOX_DIR, DEFAULT_LOAD_DIR, MAX_ATTEMPTS, BATCH_SIZE
from agents.LoaderAgent.schema import LoaderAgentState, LoadFileSchema, LoadPlanSchema

# DataFrames live here, NOT in the state
DFS = {}
# Database config
config={
        "host":os.getenv("HOST"),
        "port":os.getenv("PORT"),
        "database":os.getenv("DATABASE"),
        "user":os.getenv("USER"),
        "password":os.getenv("PASSWORD")
}


# ------------------------------------------------------------------
# Helper: structured-output call that never crashes the graph
# ------------------------------------------------------------------
def safe_invoke(chain, prompt):
    """Returns the parsed object, or None if the LLM returned empty text / invalid JSON."""
    try:
        return chain.invoke(prompt)
    except Exception:
        return None


# ------------------------------------------------------------------
# Helpers: safe SQL identifiers (names come from files, so never trust them)
# ------------------------------------------------------------------
def clean_name(text):
    name = re.sub(r"\W+", "_", str(text).strip().lower()).strip("_") or "col"
    return f"c_{name}" if name[0].isdigit() else name

def clean_columns(df):
    """Unique, lowercase, snake_case column names."""
    names, seen = [], set()
    for c in df.columns:
        base = name = clean_name(c)
        n = 2
        while name in seen:
            name = f"{base}_{n}"
            n += 1
        seen.add(name)
        names.append(name)
    return names

def pg_type(dtype):
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMP"
    return "TEXT"

def resolve_folder(name):
    """Folder name from the LLM -> absolute path INSIDE the sandbox. Empty -> default."""
    if not name.strip():
        return os.path.realpath(DEFAULT_LOAD_DIR)
    root = os.path.realpath(SANDBOX_DIR)
    path = os.path.realpath(os.path.join(root, name.strip().lstrip("/\\")))
    if not path.startswith(root + os.sep):
        raise PermissionError(f"'{name}' is outside the sandbox folder")
    return path


# ------------------------------------------------------------------
# 1. Plan load (LLM): which folder, and which files, does the request mean?
# ------------------------------------------------------------------
def plan_load(state: LoaderAgentState):
    llm = get_LLM("medium")
    prompt = f"""Read this task for a data loader and fill the fields.

Rules:
- folder: the folder name the task says the cleaned CSV files are in, relative to the
  sandbox folder (for example "cleaned" or "custom_name"). Use "" if no folder is named.
- files: CSV file names the task asks to load. Use [] if it does not name specific files.
- Copy names exactly from the task. Never invent a folder or file name.

Task:
{state.user_query}"""

    plan = safe_invoke(llm.with_structured_output(LoadPlanSchema), prompt)
    if plan is None:
        plan = LoadPlanSchema()
        state.messages = state.messages + ["[!] planning call failed, using the default folder and all files"]

    try:
        state.load_dir = resolve_folder(plan.folder)
    except PermissionError as e:
        state.load_dir = ""
        state.messages = state.messages + [f"[!] request rejected: {e}"]
        return state

    state.wanted = [f.strip() for f in plan.files if f.strip()]
    state.messages = state.messages + [f"Plan: folder={state.load_dir} | files={state.wanted or 'all'}"]
    return state


# ------------------------------------------------------------------
# 2. Scan folder: list the CSVs to load (no data loaded yet)
# ------------------------------------------------------------------
def scan_cleaned(state: LoaderAgentState):
    state.files_list = []
    state.files_cnt = -1
    if not state.load_dir or not os.path.isdir(state.load_dir):
        state.messages = state.messages + [f"[!] folder not found: {state.load_dir or '(none)'}"]
        return state

    for path in sorted(glob.glob(os.path.join(state.load_dir, "*.csv"))):
        name = os.path.basename(path)
        stem = name[:-len(".csv")]

        if state.wanted:                                   # keep only the files the task named
            wanted = {w.lower().removesuffix(".csv") for w in state.wanted}
            if stem.lower() not in wanted and stem.lower().removeprefix("clean_") not in wanted:
                continue

        table = clean_name(stem[len("clean_"):] if stem.startswith("clean_") else stem)
        state.files_list.append(LoadFileSchema(name=name, table=table))

    state.messages = state.messages + [
        f"Found {len(state.files_list)} CSV file(s) in {state.load_dir}: {[f.name for f in state.files_list]}"]
    return state


# ------------------------------------------------------------------
# 3. Select file: move to the next file and LOAD it into memory
#    A CSV loses its dtypes on disk, so date columns are re-detected here
# ------------------------------------------------------------------
def select_file(state: LoaderAgentState):
    state.files_cnt += 1
    f = state.files_list[state.files_cnt]
    state.current_file = f.name

    df = pd.read_csv(os.path.join(state.load_dir, f.name))
    for c in df.select_dtypes(include="object").columns:
        nn = df[c].dropna().astype(str)
        if nn.empty or not nn.str.match(r"^\d{4}-\d{2}-\d{2}").all():
            continue
        parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
        if parsed.notna().sum() == df[c].notna().sum():
            df[c] = parsed
    DFS[f.name] = df

    state.messages = state.messages + [
        f"--- File {state.files_cnt + 1}/{len(state.files_list)}: {f.name} -> table '{f.table}' ({len(df)} rows) ---"]
    return state


# ------------------------------------------------------------------
# 4. Create table: DROP + CREATE from the DataFrame's columns and dtypes
#    Each pass through here counts as one attempt
# ------------------------------------------------------------------
def create_table(state: LoaderAgentState):
    f = state.files_list[state.files_cnt]
    f.attempts += 1
    df = DFS[f.name]
    database_tools=DatabaseUtils(db_config=config)
    try:
        cols = ", ".join(f'"{n}" {pg_type(t)}' for n, t in zip(clean_columns(df), df.dtypes))
        database_tools.execute_sql(f'DROP TABLE IF EXISTS "{f.table}"')         # makes a retry or re-run safe
        database_tools.execute_sql(f'CREATE TABLE "{f.table}" ({cols})')
    except Exception as e:
        f.error = f"create failed: {type(e).__name__}: {str(e)[:100]}"
        state.messages = state.messages + [f"[!] attempt {f.attempts}/{MAX_ATTEMPTS}: {f.error}"]
        return state

    f.error = ""
    state.messages = state.messages + [f"Created table '{f.table}' with {df.shape[1]} columns (attempt {f.attempts}/{MAX_ATTEMPTS})"]
    return state


# ------------------------------------------------------------------
# 5. Insert rows: batched, parameterised INSERTs (NaN / NaT / NA -> NULL)
# ------------------------------------------------------------------
def insert_rows(state: LoaderAgentState):
    f = state.files_list[state.files_cnt]
    df = DFS[f.name]
    database_tools=DatabaseUtils(db_config=config)
    try:
        names = ", ".join(f'"{n}"' for n in clean_columns(df))
        one_row = "(" + ", ".join(["%s"] * df.shape[1]) + ")"
        batch = max(1, min(BATCH_SIZE, 60000 // df.shape[1]))     # PostgreSQL allows ~65k params per statement

        data = df.astype(object).where(df.notna(), None)          # real NULLs instead of NaN
        for start in range(0, len(data), batch):
            chunk = data.iloc[start:start + batch]
            params = [v for row in chunk.itertuples(index=False, name=None) for v in row]
            database_tools.execute_sql(f'INSERT INTO "{f.table}" ({names}) VALUES ' + ", ".join([one_row] * len(chunk)), params)
    except Exception as e:
        f.error = f"insert failed: {type(e).__name__}: {str(e)[:100]}"
        state.messages = state.messages + [f"[!] attempt {f.attempts}/{MAX_ATTEMPTS}: {f.error}"]
        return state

    f.rows, f.done, f.error = len(df), True, ""
    state.messages = state.messages + [f"[loaded] {f.name}: {len(df)} rows -> table '{f.table}'"]
    return state


# ------------------------------------------------------------------
# 6. Release file: free memory after a file is finished (loaded OR given up)
# ------------------------------------------------------------------
def release_file(state: LoaderAgentState):
    DFS.pop(state.current_file, None)
    return state


# ------------------------------------------------------------------
# 7. Routers
# ------------------------------------------------------------------
def after_scan(state: LoaderAgentState):
    return "select_file" if state.files_list else "build_report"

def after_create(state: LoaderAgentState):
    f = state.files_list[state.files_cnt]
    if not f.error:
        return "insert_rows"
    return "create_table" if f.attempts < MAX_ATTEMPTS else "release_file"

def after_insert(state: LoaderAgentState):
    f = state.files_list[state.files_cnt]
    if f.done or f.attempts >= MAX_ATTEMPTS:
        return "release_file"
    return "create_table"                                          # retry: drop, create, insert again

def has_next_file(state: LoaderAgentState):
    return "select_file" if state.files_cnt + 1 < len(state.files_list) else "build_report"


# ------------------------------------------------------------------
# 8. Report: names the folder, files and tables, so the orchestrator can pass them on
# ------------------------------------------------------------------
def build_report(state: LoaderAgentState):
    ok = [f for f in state.files_list if f.done]
    lines = [f"Loader finished: {len(ok)}/{len(state.files_list)} file(s) loaded from {state.load_dir or '(no folder)'}."]
    if ok:
        lines.append("Tables created in PostgreSQL: " + ", ".join(f"{f.table} ({f.rows} rows)" for f in ok) + ".")
    for f in state.files_list:
        if not f.done:
            lines.append(f"FAILED {f.name} -> {f.table}: {f.error or 'not loaded'}")
    if not state.files_list:
        lines.append("No matching CSV files were found, so nothing was loaded.")
    state.report = "\n".join(lines)
    DFS.clear()
    state.messages = state.messages + ["Report built"]
    return state