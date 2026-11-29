import ast
from pathlib import Path

FORBIDDEN_ROOTS = {"torch", "torchaudio", "rvq_codec"}


def test_runtime_has_zero_torch_or_training_imports() -> None:
    runtime_dir = Path(__file__).resolve().parents[2] / "runtime"
    assert runtime_dir.is_dir()

    for py_file in sorted(runtime_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOTS, f"{py_file} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_ROOTS, f"{py_file} imports forbidden {node.module}"
