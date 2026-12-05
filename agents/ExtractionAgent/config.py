import os

SANDBOX_DIR = "sandbox/input"
OUTPUT_DIR = "sandbox/output"
EXTRACTED_DIR = os.path.join(SANDBOX_DIR, "extracted")
REQUEST_TIMEOUT = 20
MAX_ATTEMPTS = 3          # tries per link, then move to the next link