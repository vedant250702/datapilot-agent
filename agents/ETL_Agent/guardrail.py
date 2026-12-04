import ast,os,sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")))

from agents.ETL_Agent.schema import ETLAgentState

# ---------- check_safety rules ----------
MAX_CODE_CHARS = 3000   # longer code is rejected

# Names that must never appear in generated code (harmful)
BLOCKED_NAMES = {"eval", "exec", "compile", "__import__", "open", "input", "getattr", "setattr",
                 "delattr", "globals", "locals", "vars", "breakpoint", "exit", "quit",
                 "os", "sys", "subprocess", "shutil", "pathlib", "socket"}

# Method names that run commands or delete things (harmful)
BLOCKED_ATTRS = {"system", "popen", "remove", "rmdir", "unlink", "rmtree", "kill"}

# pandas methods that read or write files (the data is already loaded in df)
FILE_IO_ATTRS = {"read_csv", "read_excel", "read_json", "read_parquet", "read_sql", "read_pickle",
                 "to_csv", "to_excel", "to_json", "to_parquet", "to_sql", "to_pickle"}

# ------------------------------------------------------------------
# Check safety: three checks on the generated code, before it runs
#    1. Syntax   : is it valid python?
#    2. Harmful  : does it use dangerous names or calls?
#    3. Secure   : does it stay inside df (no imports, files, paths, dunders)?
# ------------------------------------------------------------------
def check_safety(state: ETLAgentState):
    print("Checking the Safety")
    q = state.queries_list[state.queries_perform_cnt]
    errors = []

    # ---- 0. nothing to check (failed generation) ----
    if not q.code.strip():
        errors.append("No code to check")
    else:
        # ---- 1. SYNTAX: must parse, otherwise the other checks can't run ----
        try:
            tree = ast.parse(q.code)
        except SyntaxError as e:
            tree = None
            errors.append(f"Syntax error: {e}")

        if tree is not None:
            for node in ast.walk(tree):
                # ---- 2. HARMFUL: dangerous names and method calls ----
                if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
                    errors.append(f"Harmful: `{node.id}` is not allowed")
                if isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
                    errors.append(f"Harmful: `.{node.attr}` is not allowed")

                # ---- 3. SECURE: stay inside df ----
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    errors.append("Secure: imports are not allowed (`pd` and `np` are already available)")
                if isinstance(node, ast.Attribute) and node.attr in FILE_IO_ATTRS:
                    errors.append(f"Secure: file access `.{node.attr}` is not allowed")
                if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                    errors.append(f"Secure: dunder access `.{node.attr}` is not allowed")
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s = node.value
                    if ".." in s or s.startswith(("/", "\\", "~")) or "://" in s or (len(s) > 2 and s[1] == ":" and s[2] in "/\\"):
                        errors.append(f"Secure: path-like string {s[:30]!r} is not allowed")

            # must actually work on df
            if not any(isinstance(n, ast.Name) and n.id == "df" for n in ast.walk(tree)):
                errors.append("Secure: code must use the variable `df`")

        if len(q.code) > MAX_CODE_CHARS:
            errors.append(f"Secure: code is too long ({len(q.code)} > {MAX_CODE_CHARS} chars)")

    errors = list(dict.fromkeys(errors))      # remove repeated messages, keep order
    state.guard_errors = errors
    state.guard_ok = not errors

    if state.guard_ok:
        state.messages = [f"Safety check passed for {q.title}"]
    else:
        # store on the query so generate_query feeds it back to the LLM on the retry
        q.error = "Safety check failed: " + " | ".join(errors)
        state.messages = [q.error]
    return state
