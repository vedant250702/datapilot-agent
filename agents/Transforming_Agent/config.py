import builtins

# Folders: we only read from SANDBOX_DIR and only write to OUTPUT_DIR
SANDBOX_DIR = "sandbox/input"
OUTPUT_DIR = "sandbox/output"

# Limits
MAX_ATTEMPTS = 3          # code generation attempts per query
MAX_ROW_LOSS_PCT = 20     # a single query may not remove more than 20% of the rows

# Builtins the generated code may use when we exec() it
SAFE_BUILTINS = {n: getattr(builtins, n) for n in
                 ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance",
                  "len", "list", "max", "min", "range", "round", "set", "sorted", "str", "sum",
                  "tuple", "zip", "print"]}



# ---- deterministic cleaning thresholds ----
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "missing"}
COL_DROP_NULL_PCT = 60        # column with MORE nulls than this % is dropped
CAT_UNKNOWN_NULL_PCT = 30     # text column with more nulls than this % is filled with "Unknown", not the mode
TYPE_CONVERT_MIN_PCT = 90     # % of non-null values that must parse before a column is converted
LOW_CARDINALITY_MAX = 50      # text column with <= this many unique values is treated as a category
NON_NEGATIVE_HINTS = ("age", "price", "amount", "qty", "quantity", "salary", "cost", "revenue", "count", "total")
SKIP_CASE_HINTS = ("email", "url", "link", "id", "code", "uuid", "path")
MAX_AGE = 120
BOOL_MAP = {"true": True, "false": False, "yes": True, "no": False, "y": True, "n": False}

