import os

SANDBOX_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "sandbox"))
DEFAULT_LOAD_DIR = os.path.join(SANDBOX_DIR, "output")   # used when the request names no folder
MAX_ATTEMPTS = 3                                          # tries per file, then move to the next file
BATCH_SIZE = 500                                          # rows per INSERT statement