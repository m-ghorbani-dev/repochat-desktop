from pathlib import PurePosixPath


def sanitize_repository_path(raw_path):
    """Reject absolute paths and parent traversal before reading a repository file."""
    path = PurePosixPath(raw_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe repository path")
    return path.as_posix()
