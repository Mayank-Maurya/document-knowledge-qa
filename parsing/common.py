import hashlib
from pathlib import Path

def file_id(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]