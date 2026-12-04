import io, os, re, glob, sys
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.llm import get_LLM
from agents.ETL_Agent.config import (SANDBOX_DIR, OUTPUT_DIR, MAX_ROW_LOSS_PCT, SAFE_BUILTINS)
from agents.ETL_Agent.schema import (ETLAgentState, FilesListSchema, QueriesListSchema,
                                     SelectedFilesSchema, QueriesPlan, GeneratedCodeSchema)

# DataFrames live here, NOT in the state, because DataFrames don't serialize well
DFS = {}


# ------------------------------------------------------------------
# Helper: structured-output call that never crashes the graph
# ------------------------------------------------------------------
def safe_invoke(chain, prompt):
    """Returns the parsed object, or None if the LLM returned empty text / invalid JSON."""
    try:
        return chain.invoke(prompt)
    except Exception as e:
        print(f"[structured output failed] {type(e).__name__}: {str(e)[:120]}")
        return None


# ------------------------------------------------------------------
# Helper: builds the text profile the LLM reads
# ------------------------------------------------------------------
def make_profile(df):
    # df.info() prints to a buffer, so capture it as a string
    buf = io.StringIO()
    df.info(buf=buf)

    # unique values of each categorical column (first 20 only, so a high-cardinality
    # column like an ID or name can't flood the prompt)
    uniques = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        vals = df[col].dropna().unique()
        uniques.append(f"- {col} ({len(vals)} unique): {list(vals[:20])}")

    return (f"info():\n{buf.getvalue()}\n"
            f"describe():\n{df.describe(include='all').to_string()}\n\n"
            f"Unique values of categorical columns (first 20):\n{chr(10).join(uniques) or 'none'}\n\n"
            f"Nulls:\n{df.isna().sum().to_string()}\n"
            f"Duplicate rows: {df.duplicated().sum()}")[:8000]   # cap the prompt size


# ------------------------------------------------------------------
# 1. Curate user query: rewrite the raw request as one clear goal
# ------------------------------------------------------------------
def curate_query(state: ETLAgentState):
    llm = get_LLM("medium")

    prompt = f"""You are a senior data engineer. Turn the user's request into ONE precise
data-cleaning goal for CSV files processed with pandas.

Rules:
- Keep the user's intent. Do not add work they did not ask for.
- If the request is vague (for example "clean the data"), state the standard cleaning scope:
  fix data types, trim whitespace, normalise text casing, handle missing values,
  remove duplicate rows, fix inconsistent category spellings.
- Mention any specific columns, files or rules the user named.
- Write 1 to 3 sentences. No bullet points, no explanation, no quotes.
- Return ONLY the goal text.

User request:
{state.user_query}"""

    state.user_query = llm.invoke(prompt).content.strip()
    # messages uses the `add` reducer: we set only the NEW line and LangGraph appends it
    state.messages = [f"Goal: {state.user_query}"]
    return state


# ------------------------------------------------------------------
# 2. Scan the directory: load every CSV and store its details in files_list
#    (no LLM here)
# ------------------------------------------------------------------
def scan_directory(state: ETLAgentState):
    state.files_list = []
    for path in sorted(glob.glob(os.path.join(SANDBOX_DIR, "*.csv"))):
        name = os.path.basename(path)
        df = pd.read_csv(path)
        DFS[name] = df                       # keep the data outside the state
        state.files_list.append(FilesListSchema(
            name=name, rows=len(df), cols=df.shape[1],
            dtypes={c: str(t) for c, t in df.dtypes.items()}))
    state.messages = [f"Found {len(state.files_list)} CSV file(s)"]
    return state


# ------------------------------------------------------------------
# 3. Store the file names: structured output returns list[str]
# ------------------------------------------------------------------
def store_file_names(state: ETLAgentState):
    llm = get_LLM("medium")
    summary = "\n".join(f"- {f.name}: {f.rows} rows, {f.cols} cols, dtypes={f.dtypes}"
                        for f in state.files_list)

    prompt = f"""You are a data engineer deciding which CSV files must be modified.

Goal:
{state.user_query}

Available CSV files (name, size, column dtypes):
{summary}

Instructions:
- Select every file that needs changes to achieve the goal.
- If the goal is general (for example "clean all the data"), select ALL files.
- If the goal names specific files or columns, select only the files that contain them.
- Copy file names EXACTLY as listed above. Never invent or rename a file.

Output format: return a JSON object with one key "files" holding a list of file names, e.g.
{{"files": ["sales.csv", "customers.csv"]}}
If no file needs changes return {{"files": []}}. Never return an empty reply."""

    # structured output: the LLM must return SelectedFilesSchema(files=[...])
    result = safe_invoke(llm.with_structured_output(SelectedFilesSchema), prompt)
    picked = set(result.files) if result else set()

    # keep only names that really exist (drops anything the LLM invented)
    state.files_list = [f for f in state.files_list if f.name in picked]
    state.files_cnt = -1                     # file index starts at -1; select_file does += 1
    state.messages = [f"Files to modify: {[f.name for f in state.files_list]}"]
    print(f"Files to modify {state.messages}")
    return state


# ------------------------------------------------------------------
# 4. Select file: move to the next file and reset the per-file state
# ------------------------------------------------------------------
def select_file(state: ETLAgentState):
    state.files_cnt += 1                     # first line
    state.current_file = state.files_list[state.files_cnt].name
    state.queries_list = []                  # fresh query list for this file
    state.queries_perform_cnt = -1           # query index starts at -1; select_query does += 1
    state.current_query = ""
    state.analysis_cnt = 0                   # fresh analysis counter for this file
    state.messages = [f"--- File {state.files_cnt + 1}/{len(state.files_list)}: {state.current_file} ---"]
    print(f"Current selected file: {state.current_file}, [{state.files_cnt+1}/{len(state.files_list)}]")
    return state


# ------------------------------------------------------------------
# 5. Schema details: profile the CURRENT df
#    Runs for the first look AND after every finished round of queries,
#    so analyze always sees the modified data
# ------------------------------------------------------------------
def schema_details(state: ETLAgentState):
    print("Fetching the Schema details ...")
    df = DFS[state.current_file]
    state.profile_text = make_profile(df)
    state.messages = [f"Profiled {state.current_file}: {len(df)} rows, {df.shape[1]} cols"]
    
    return state


# ------------------------------------------------------------------
# 6. Analyze (2 steps) with structured output
#    Step 1: what is needed.  Step 2: cross-check what step 1 missed.
#    On later rounds it also receives the queries already performed.
# ------------------------------------------------------------------
def analyze(state: ETLAgentState):
    print("Analyzing . . .")
    llm = get_LLM("medium")
    planner = llm.with_structured_output(QueriesPlan)   # forces a valid list of queries
    # if your model still returns empty replies, try:
    # planner = llm.with_structured_output(QueriesPlan, method="json_schema")

    # queries from earlier rounds, with their status, so the LLM doesn't repeat them
    performed = "\n".join(
        f"- {q.title}: {q.description} [{'done' if q.done else 'failed'}]"
        for q in state.queries_list) or "none"

    # ---- step 1: what is needed ----
    prompt1 = f"""You are a senior data engineer planning pandas cleaning steps for ONE CSV file.

Goal:
{state.user_query}

File: {state.current_file}

Current data profile (this already reflects every query listed under "performed"):
{state.profile_text}

Queries already performed (never repeat these, and do not retry [failed] ones unless you
describe a clearly different approach):
{performed}

Task: list every NEW operation still needed. Look at the profile for:
1. Wrong dtypes (numbers or dates stored as text, numeric columns stored as object).
2. Leading/trailing whitespace and inconsistent casing in text columns.
3. Inconsistent category spellings visible in the unique values (for example "NY", "ny", "New York").
4. Missing values (decide per column: fill with median/mode/constant, or drop rows only if few).
5. Fully duplicate rows.
6. Columns that are useless (all null, a single constant value).
7. Impossible values visible in describe() (negative ages, prices of 0, future dates).

Rules:
- Use ONLY column names that exist in the profile, spelled exactly.
- One query = one single operation on one column or one concern. Do not combine many things.
- ORDER the queries safest first: dtype fixes, then whitespace/casing, then category fixes, then
  missing values, then invalid values, then duplicates, then dropping columns LAST.
- Be conservative: never plan an operation that would remove more than 20% of the rows.
- "title": short snake_case, unique, e.g. "convert_order_date_to_datetime".
- "description": one clear sentence naming the column(s) and the exact action,
  e.g. "Convert the order_date column to datetime, turning unparseable values into NaT".
- Leave code, attempts, error and done at their defaults.

Output: a JSON object {{"queries": [ ... ]}}. If the data is already clean return exactly
{{"queries": []}}. Always return the JSON object. Never return an empty reply."""

    r1 = safe_invoke(planner, prompt1)
    pass1 = r1.queries if r1 else []

    # ---- step 2: cross-check, what did step 1 miss? ----
    planned = performed + "\n" + "\n".join(f"- {q.title}: {q.description}" for q in pass1)

    prompt2 = f"""You are a second, independent reviewer of a data-cleaning plan for ONE CSV file.

Goal:
{state.user_query}

File: {state.current_file}

Current data profile:
{state.profile_text}

Already performed or planned (do not repeat any of these):
{planned}

Task: cross-check the profile against the plan above and find what is MISSING. Check each
column once: dtype, whitespace/casing, category spellings, nulls, impossible values, and
duplicates for the whole table.

Rules:
- Add a query only if the profile clearly shows a problem that no existing query covers.
- Use ONLY existing column names, spelled exactly.
- One query = one operation. Same "title" and "description" style as the plan above.
- Do not add work that the goal does not need.
- Leave code, attempts, error and done at their defaults.

Output: a JSON object {{"queries": [ ... ]}} with the additional queries.
If the plan already covers everything, return exactly {{"queries": []}}.
Always return the JSON object, even when nothing is missing. Never return an empty reply."""

    r2 = safe_invoke(planner, prompt2)
    pass2 = r2.queries if r2 else []

    # ---- merge: append only NEW titles ----
    seen = {q.title for q in state.queries_list}
    added = 0
    for q in pass1 + pass2:
        title = re.sub(r"\W+", "_", q.title.lower()).strip("_")   # clean snake_case title
        if title and title not in seen:
            seen.add(title)
            # rebuild with only title + description, so any code/done the LLM filled is discarded
            state.queries_list.append(QueriesListSchema(title=title, description=q.description))
            added += 1
    state.analysis_cnt += 1                  # this round counts toward the analysis cap
    state.messages = [f"Analysis round {state.analysis_cnt}: {added} new queries "
                      f"({len(pass1)} step 1, {len(pass2)} step 2)"]
    
    return state


# ------------------------------------------------------------------
# 7. Select query: move to the next query in the list
# ------------------------------------------------------------------
def select_query(state: ETLAgentState):
    state.queries_perform_cnt += 1           # first line
    q = state.queries_list[state.queries_perform_cnt]
    state.current_query = q.title
    state.guard_ok = False                   # reset the verdict for the new query
    state.guard_errors = []
    state.messages = [f"Query {state.queries_perform_cnt + 1}/{len(state.queries_list)}: {q.title}"]
    print(f"Current selected Query: {state.current_query}, [{state.queries_perform_cnt+1}/{len(state.queries_list)}]")
    return state


# ------------------------------------------------------------------
# 8. Generate pandas query: structured output returns the code
# ------------------------------------------------------------------
def generate_query(state: ETLAgentState):
    print("Generating Query . . .")
    llm = get_LLM("medium")
    q = state.queries_list[state.queries_perform_cnt]
    log = "\n".join(state.messages[-15:])    # last 15 log lines so the LLM knows what happened

    prompt = f"""You are an expert pandas developer. Write Python code for ONE cleaning step.

            Step to perform:
            {q.description}

            Current data profile (the DataFrame is already loaded in the variable `df`):
            {state.profile_text}

            Recent log:
            {log}

            Hard rules (code that breaks them is rejected by a safety check):
            - Work on the existing variable `df` and reassign it, e.g. df = df.drop(columns=["x"]).
            - `pd` (pandas) and `np` (numpy) are already available. Do NOT write any import.
            - No file or path access: no read_csv, to_csv, open, os, sys, subprocess.
            - No eval, exec, getattr, setattr, or double-underscore attributes.
            - Do ONLY this step. Do not touch other columns or add extra cleaning.
            - Do not remove rows unless the step says to. Never remove more than 20% of the rows.
            - Do not print anything and do not create other DataFrames you do not need.

            Style rules:
            - Use the column names EXACTLY as in the profile. Check that a column exists before using it
            if the step depends on it: if "col" in df.columns.
            - Converting types: pd.to_numeric(df["c"], errors="coerce"), pd.to_datetime(df["c"], errors="coerce").
            - Text cleanup: df["c"] = df["c"].astype("string").str.strip() (keeps missing values as <NA>).
            - Missing values: fill with the median for numbers, the mode for categories, or the value the
            step names. Assign back, never use inplace=True on a column selection.
            - Mapping category spellings: use a dict with .replace() or .map() and keep unmapped values.

            Output: a JSON object with one key "code" holding ONLY plain python code, no markdown fences,
            no comments about the task, no explanation. Never return an empty reply."""
    # on a retry, show the LLM its previous code and the error
    if q.error:
        prompt += f"""

            Your previous attempt FAILED.
            Previous code:
            {q.code}

            Error:
            {q.error}

            Fix the cause of this exact error and return the corrected full code.   
    """

    # structured output: the LLM must return GeneratedCodeSchema(code="...")
    result = safe_invoke(llm.with_structured_output(GeneratedCodeSchema), prompt)
    q.attempts += 1                          # counts toward MAX_ATTEMPTS

    if result is None or not result.code.strip():
        # no usable output: store an error so the retry logic kicks in
        q.code = ""
        q.error = "LLM returned no code"
        state.messages = [f"Generate failed for {q.title} (attempt {q.attempts}): no code returned"]
        return state

    # models sometimes wrap the code in markdown fences even inside JSON, so strip them
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", result.code.strip())
    q.code = code.strip()
    state.messages = [f"Generated code for {q.title} (attempt {q.attempts})"]
    return state


# ------------------------------------------------------------------
# 9. Execute query: run the code, validate, commit, save, tick
#     This is the ONLY place `done` becomes True
# ------------------------------------------------------------------
def execute_query(state: ETLAgentState):
    print("Executing the Query . . .")
    q = state.queries_list[state.queries_perform_cnt]
    before = DFS[state.current_file]
    # run on a COPY, so a failed query can't corrupt the real data
    namespace = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np, "df": before.copy()}
    try:
        if len(before) == 0:
            raise ValueError("Source file is empty")          # also prevents division by zero below
        exec(q.code, namespace)
        after = namespace["df"]                               # the generated code reassigns df
        if not isinstance(after, pd.DataFrame):
            raise ValueError("df is not a DataFrame after the code ran")
        if len(after) == 0:
            raise ValueError("Result is empty")
        loss = (len(before) - len(after)) / len(before) * 100
        if loss > MAX_ROW_LOSS_PCT:
            raise ValueError(f"Row loss {loss:.1f}% is above {MAX_ROW_LOSS_PCT}%")
    except Exception as e:
        # store the error on the query so generate_query can feed it back on the retry
        q.error = f"Execution failed: {type(e).__name__}: {e}"
        state.guard_ok = False
        state.messages = [q.error]
        return state

    # everything passed: commit the new df
    DFS[state.current_file] = after

    # save the cleaned file, only inside OUTPUT_DIR (realpath blocks ../ tricks)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.realpath(os.path.join(OUTPUT_DIR, f"clean_{os.path.basename(state.current_file)}"))
    if not out.startswith(os.path.realpath(OUTPUT_DIR) + os.sep):
        raise PermissionError("Output path is outside the output folder")
    after.to_csv(out, index=False)

    q.done = True                            # the only place done becomes True
    q.error = ""
    state.guard_ok = True
    state.messages = [f"[x] {q.title}: rows {len(before)} -> {len(after)}, saved {out}"]
    return state