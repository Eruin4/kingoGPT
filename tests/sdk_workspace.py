"""Optional Hermes workspace operations; independent of inference providers."""
import json
from pathlib import Path


class Workspace:
    """File operations confined to an explicitly selected workspace."""

    def __init__(self, root: str | Path, *, allow_write: bool = False):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Workspace must be a directory.")
        self.allow_write = allow_write
        self.max_bytes = 128_000

    def _path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Use a path relative to the selected workspace.")
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("Path escapes the selected workspace.")
        for part in resolved.relative_to(self.root).parts:
            if (part in {".git", ".ssh", ".aws", ".venv", "state", ".kingogpt", "node_modules", "__pycache__", "kingogpt_config.json"}
                    or part.startswith(".env") or "token_cache" in part
                    or "chrome_profile" in part or part.endswith((".pem", ".key"))):
                raise ValueError("This path is excluded from agent file access.")
        return resolved

    def list_directory(self, path: str = ".") -> str:
        """List immediate children of a workspace-relative directory."""
        folder = self._path(path)
        items = []
        for item in sorted(folder.iterdir()):
            relative = str(item.relative_to(self.root))
            try:
                self._path(relative)
            except ValueError:
                continue
            items.append(relative + ("/" if item.is_dir() else ""))
            if len(items) == 200:
                break
        return json.dumps(items, ensure_ascii=False)

    def read_file(self, path: str) -> str:
        """Read a UTF-8 text file, at most 128 KB, using a workspace-relative path."""
        target = self._path(path)
        with target.open("rb") as file:
            data = file.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError("File exceeds the 128 KB read limit.")
        return data.decode("utf-8")

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a UTF-8 file with the complete supplied content."""
        if not self.allow_write:
            raise PermissionError("File writing is disabled.")
        target = self._path(path)
        data = content.encode("utf-8")
        if len(data) > self.max_bytes:
            raise ValueError("Content exceeds the 128 KB write limit.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return json.dumps({"path": path, "bytes_written": len(data)})

def workspace_functions(workspace: Workspace):
    from agents import function_tool

    functions = [function_tool(workspace.list_directory), function_tool(workspace.read_file)]
    if workspace.allow_write:
        functions.append(function_tool(workspace.write_file))
    return functions
