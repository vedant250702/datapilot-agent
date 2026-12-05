import io, os, re, glob, sys
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.llm import get_LLM
from agents.TransformationAgent.config import (SANDBOX_DIR, OUTPUT_DIR, MAX_ROW_LOSS_PCT, NULL_TOKENS,
                                     COL_DROP_NULL_PCT, CAT_UNKNOWN_NULL_PCT, TYPE_CONVERT_MIN_PCT,
                                     LOW_CARDINALITY_MAX, NON_NEGATIVE_HINTS, SKIP_CASE_HINTS,
                                     MAX_AGE, BOOL_MAP)
from agents.TransformationAgent.schema import (TransformingAgentState, FilesListSchema, SelectedFilesSchema)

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
# Helper: builds the text profile (kept for logging / debugging)
# ------------------------------------------------------------------
def make_profile(df):
    buf = io.StringIO()
    df.info(buf=buf)
    uniques = []
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        vals = df[col].dropna().unique()
        uniques.append(f"- {col} ({len(vals)} unique): {list(vals[:20])}")
    return (f"info():\n{buf.getvalue()}\n"
            f"describe():\n{df.describe(include='all').to_string()}\n\n"
            f"Unique values of categorical columns (first 20):\n{chr(10).join(uniques) or 'none'}\n\n"
            f"Nulls:\n{df.isna().sum().to_string()}\n"
            f"Duplicate rows: {df.duplicated().sum()}")[:8000]


# ------------------------------------------------------------------
# Helper: run ONE deterministic step on a COPY, guard it, commit it
#   fn(df) must return (new_df, [notes]). A failed or too-destructive step
#   is skipped and logged, so one bad step never kills the file.
# ------------------------------------------------------------------
def run_step(state: TransformingAgentState, name, fn):
    before = DFS[state.current_file]
    try:
        after, notes = fn(before.copy())
        if len(after) == 0:
            raise ValueError("Result is empty")
        original_rows = state.files_list[state.files_cnt].rows
        loss = (original_rows - len(after)) / original_rows * 100 if original_rows else 0
        if loss > MAX_ROW_LOSS_PCT:
            raise ValueError(f"Total row loss {loss:.1f}% is above {MAX_ROW_LOSS_PCT}%")
    except Exception as e:
        state.messages = [f"[!] {name} skipped: {type(e).__name__}: {e}"]
        print(f"[!] {name} skipped: {e}")
        return state

    DFS[state.current_file] = after
    detail = f" | {'; '.join(notes)}" if notes else ""
    state.messages = [f"[x] {name}: rows {len(before)} -> {len(after)}, "
                      f"cols {before.shape[1]} -> {after.shape[1]}{detail}"]
    print(state.messages[-1])
    return state


def _text_cols(df):
    return [c for c in df.columns
            if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]


# ------------------------------------------------------------------
# 1. Curate user query (LLM, unchanged)
# ------------------------------------------------------------------
def curate_query(state: TransformingAgentState):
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
    state.messages = [f"Goal: {state.user_query}"]
    return state



# ------------------------------------------------------------------
# 2. Scan the directory: read only a SAMPLE of each CSV (for the LLM file picker)
#    and count rows in chunks, so no full file is ever held in memory
# ------------------------------------------------------------------
def scan_directory(state: TransformingAgentState):
    state.files_list = []
    for path in sorted(glob.glob(os.path.join(SANDBOX_DIR, "*.csv"))):
        name = os.path.basename(path)

        sample = pd.read_csv(path, nrows=1000)                    # enough to see columns and dtypes
        rows = sum(len(chunk) for chunk in                        # row count without loading the file
                   pd.read_csv(path, usecols=[0], chunksize=100_000))

        state.files_list.append(FilesListSchema(
            name=name, rows=rows, cols=sample.shape[1],
            dtypes={c: str(t) for c, t in sample.dtypes.items()}))
    state.messages = [f"Found {len(state.files_list)} CSV file(s)"]
    return state


# ------------------------------------------------------------------
# 3. Store the file names (LLM, unchanged)
# ------------------------------------------------------------------
def store_file_names(state: TransformingAgentState):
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

    result = safe_invoke(llm.with_structured_output(SelectedFilesSchema), prompt)
    picked = set(result.files) if result else set()

    state.files_list = [f for f in state.files_list if f.name in picked]
    state.files_cnt = -1
    state.messages = [f"Files to modify: {[f.name for f in state.files_list]}"]
    print(f"Files to modify {state.messages}")
    return state


# ------------------------------------------------------------------
# 4. Select file: move to the next file, LOAD it into memory,
#    and refresh its details from the full data
# ------------------------------------------------------------------
def select_file(state: TransformingAgentState):
    state.files_cnt += 1
    f = state.files_list[state.files_cnt]
    state.current_file = f.name
    state.profile_text = ""

    df = pd.read_csv(os.path.join(SANDBOX_DIR, f.name))
    DFS[f.name] = df                                              # only the current file lives in memory

    # replace the sample-based details with the exact ones (run_step's row-loss guard reads f.rows)
    f.rows = len(df)
    f.cols = df.shape[1]
    f.dtypes = {c: str(t) for c, t in df.dtypes.items()}

    state.messages = [f"--- File {state.files_cnt + 1}/{len(state.files_list)}: {state.current_file} ---"]
    print(f"Current selected file: {state.current_file}, [{state.files_cnt+1}/{len(state.files_list)}]")
    return state

# ------------------------------------------------------------------
# 5. Schema details: profile the ORIGINAL df (for the log only)
# ------------------------------------------------------------------
def schema_details(state: TransformingAgentState):
    print("Fetching the Schema details ...")
    df = DFS[state.current_file]
    state.profile_text = make_profile(df)
    state.messages = [f"Profiled {state.current_file}: {len(df)} rows, {df.shape[1]} cols"]
    return state


# ------------------------------------------------------------------
# 6. Clean text: strip column names, trim/collapse whitespace,
#    turn placeholder tokens ("N/A", "null", "-", "") into real NaN
# ------------------------------------------------------------------
def _clean_text(df):
    notes = []
    df.columns = [str(c).strip() for c in df.columns]
    nulls_made = 0
    for c in _text_cols(df):
        s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        is_token = s.str.lower().isin(NULL_TOKENS).fillna(False)
        nulls_made += int(is_token.sum())
        df[c] = s.mask(is_token)
    if nulls_made:
        notes.append(f"{nulls_made} placeholder values -> NaN")
    return df, notes

def clean_text(state: TransformingAgentState):
    return run_step(state, "clean_text", _clean_text)


# ------------------------------------------------------------------
# 7. Fix dtypes: text -> boolean / numeric / datetime when >= TYPE_CONVERT_MIN_PCT parses
# ------------------------------------------------------------------
def _fix_dtypes(df):
    notes = []
    date_shape = r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    for c in _text_cols(df):
        s = df[c].astype("string")
        nn = s.dropna()
        if nn.empty:
            continue

        # boolean-like (yes/no, true/false)
        if set(nn.str.lower().unique()) <= set(BOOL_MAP):
            df[c] = s.str.lower().map(BOOL_MAP).astype("boolean")
            notes.append(f"{c}->bool")
            continue

        # numeric (strips currency symbols, thousands commas, % and spaces)
        cleaned = s.str.replace(r"[,$€£₹%\s]", "", regex=True)
        num = pd.to_numeric(cleaned, errors="coerce")
        if num.notna().sum() / len(nn) * 100 >= TYPE_CONVERT_MIN_PCT:
            lost = int(num.isna().sum() - s.isna().sum())      # values that could not be parsed
            if (num.dropna() % 1 == 0).all():
                num = num.astype("Int64")
            df[c] = num
            notes.append(f"{c}->{num.dtype}" + (f" ({lost} unparseable->NaN)" if lost else ""))
            continue

        # datetime (only if the values LOOK like dates, so random text is never parsed)
        if nn.str.match(date_shape).sum() / len(nn) * 100 >= TYPE_CONVERT_MIN_PCT:
            dt = pd.to_datetime(s, errors="coerce", format="mixed")
            if dt.notna().sum() / len(nn) * 100 >= TYPE_CONVERT_MIN_PCT:
                df[c] = dt
                notes.append(f"{c}->datetime")
    return df, notes

def fix_dtypes(state: TransformingAgentState):
    return run_step(state, "fix_dtypes", _fix_dtypes)


# ------------------------------------------------------------------
# 8. Normalise categories: "NY", "ny", "Ny" -> the most frequent spelling
#    (acronyms are preserved because the majority spelling wins)
# ------------------------------------------------------------------
def _normalize_categories(df):
    notes = []
    for c in _text_cols(df):
        if any(h in c.lower() for h in SKIP_CASE_HINTS):
            continue
        s = df[c].astype("string")
        nunique = s.nunique()
        if nunique == 0 or nunique > LOW_CARDINALITY_MAX or nunique / max(len(df), 1) > 0.5:
            continue
        key = s.str.lower()
        canon = s.groupby(key).agg(lambda x: x.value_counts().idxmax())
        new = key.map(canon)
        merged = nunique - new.nunique()
        if merged > 0:
            df[c] = new
            notes.append(f"{c}: merged {merged} spelling variant(s)")
    return df, notes

def normalize_categories(state: TransformingAgentState):
    return run_step(state, "normalize_categories", _normalize_categories)


# ------------------------------------------------------------------
# 9. Fix invalid values: negatives in "must be positive" columns, impossible ages -> NaN
#    (handle_missing then fills them with the median)
# ------------------------------------------------------------------
def _fix_invalid_values(df):
    notes = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        name = c.lower()
        if any(h in name for h in NON_NEGATIVE_HINTS):
            bad = df[c] < 0
            if "age" in name.split("_") or name == "age":
                bad = bad | (df[c] > MAX_AGE)
            n = int(bad.fillna(False).sum())
            if n:
                df.loc[bad.fillna(False), c] = np.nan
                notes.append(f"{c}: {n} invalid -> NaN")
    return df, notes

def fix_invalid_values(state: TransformingAgentState):
    return run_step(state, "fix_invalid_values", _fix_invalid_values)


# ------------------------------------------------------------------
# 10. Remove duplicates: fully empty rows and fully duplicate rows
# ------------------------------------------------------------------
def _remove_duplicates(df):
    n0 = len(df)
    df = df.dropna(how="all")
    n1 = len(df)
    df = df.drop_duplicates()
    return df, [f"{n0 - n1} empty rows, {n1 - len(df)} duplicate rows removed"]

def remove_duplicates(state: TransformingAgentState):
    return run_step(state, "remove_duplicates", _remove_duplicates)


# ------------------------------------------------------------------
# 11. Handle missing values (the rule set you asked for)
#     null % > COL_DROP_NULL_PCT        -> drop the column
#     numeric                            -> fill with median
#     bool / datetime                    -> bool: mode, datetime: left as NaT
#     text, null % <= CAT_UNKNOWN_NULL_PCT -> fill with mode
#     text, null % >  CAT_UNKNOWN_NULL_PCT -> fill with "Unknown" (mode would distort the data)
# ------------------------------------------------------------------
def _handle_missing(df):
    notes = []
    for c in list(df.columns):
        pct = df[c].isna().mean() * 100
        if pct == 0:
            continue

        if pct > COL_DROP_NULL_PCT:
            df = df.drop(columns=[c])
            notes.append(f"{c}: dropped ({pct:.0f}% null)")
            continue

        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            notes.append(f"{c}: {pct:.0f}% NaT left as is")
        elif pd.api.types.is_bool_dtype(s):
            mode = s.mode(dropna=True)
            if len(mode):
                df[c] = s.fillna(mode.iloc[0])
                notes.append(f"{c}: mode ({pct:.0f}%)")
        elif pd.api.types.is_numeric_dtype(s):
            med = s.median()
            fill = int(round(med)) if str(s.dtype).startswith("Int") else med
            df[c] = s.fillna(fill)
            notes.append(f"{c}: median={fill} ({pct:.0f}%)")
        else:
            mode = s.mode(dropna=True)
            if pct <= CAT_UNKNOWN_NULL_PCT and len(mode):
                df[c] = s.fillna(mode.iloc[0])
                notes.append(f"{c}: mode={mode.iloc[0]} ({pct:.0f}%)")
            else:
                df[c] = s.fillna("Unknown")
                notes.append(f"{c}: 'Unknown' ({pct:.0f}%)")
    return df, notes

def handle_missing(state: TransformingAgentState):
    return run_step(state, "handle_missing", _handle_missing)


# ------------------------------------------------------------------
# 12. Drop constant columns (a single value everywhere carries no information)
# ------------------------------------------------------------------
def _drop_constant_columns(df):
    if len(df) < 2:
        return df, []
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    return df.drop(columns=const), ([f"dropped {const}"] if const else [])

def drop_constant_columns(state: TransformingAgentState):
    return run_step(state, "drop_constant_columns", _drop_constant_columns)


# ------------------------------------------------------------------
# 13. Save file: write the cleaned df, only inside OUTPUT_DIR, then FREE the memory
# ------------------------------------------------------------------
def save_file(state: TransformingAgentState):
    df = DFS[state.current_file]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.realpath(os.path.join(OUTPUT_DIR, f"clean_{os.path.basename(state.current_file)}"))
    if not out.startswith(os.path.realpath(OUTPUT_DIR) + os.sep):
        raise PermissionError("Output path is outside the output folder")
    df.to_csv(out, index=False)

    state.files_list[state.files_cnt].done = True
    state.messages = [f"[saved] {state.current_file}: {len(df)} rows, {df.shape[1]} cols -> {out}"]
    # print(state.messages[-1])

    del DFS[state.current_file]                                   # release the df once it is saved
    return state



# ------------------------------------------------------------------
# 14. Building Report
# ------------------------------------------------------------------
def build_report(state: TransformingAgentState):
    state.report = "\n".join(state.messages)
    state.messages = ["Report built"]
    return state