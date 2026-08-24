"""
Central place for every tunable limit used by the sandbox and extractors.

Nothing in sandbox/ or extractors/ should hardcode a number — import it
from here so the whole team is tuning the same knobs.
"""

# --- Zip-bomb / ratio checks -------------------------------------------------
MAX_COMPRESSION_RATIO = 100          # uncompressed_size / compressed_size
MIN_COMPRESSED_SIZE_FOR_RATIO_CHECK = 1024  # bytes; skip ratio check on tiny archives

# --- Hard ceilings, independent of ratio ------------------------------------
MAX_TOTAL_UNCOMPRESSED_BYTES = 500 * 1024 * 1024   # 500 MB
MAX_ENTRY_COUNT = 20_000
MAX_SINGLE_FILE_BYTES = 100 * 1024 * 1024          # 100 MB

# --- Streaming abort (RAR/7z solid archives) --------------------------------
STREAM_CHECK_INTERVAL_BYTES = 4 * 1024 * 1024      # re-check counters every 4 MB

# --- Sandbox resource limits -------------------------------------------------
SANDBOX_CPU_SECONDS = 30
SANDBOX_MEMORY_BYTES = 512 * 1024 * 1024           # 512 MB
SANDBOX_WALL_TIMEOUT_SECONDS = 60

# --- Filter rules (kept here so sandbox + all extractors agree) ------------
DROP_DIR_NAMES = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    "vendor", "dist", "build", ".idea", ".vscode",
}

DROP_FILE_EXTENSIONS = {
    ".pyc", ".class", ".o", ".so", ".dll", ".exe", ".dylib",
    ".jar",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".woff", ".woff2",
    ".sqlite", ".sqlite3", ".db", ".sqlite-shm", ".sqlite-wal",
}

# --- Supported archive formats ----------------------------------------------
ZIP_LIKE_EXTENSIONS = {".zip", ".jar", ".apk"}
TAR_LIKE_EXTENSIONS = {".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2"}
RAR_7Z_EXTENSIONS = {".rar", ".7z"}
