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

