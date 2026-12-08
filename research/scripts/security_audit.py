#!/usr/bin/env python3
"""Automated security & release-readiness auditor for hft-microstructure-sim."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import dashboard
import upload_to_neon


BANNED_CALL_NAMES = {"eval", "exec", "compile", "__import__"}
BANNED_ATTR_CALLS = {
    ("yaml", "load"),
    ("yaml", "unsafe_load"),
    ("pickle", "load"),
    ("pickle", "loads"),
    ("marshal", "load"),
    ("marshal", "loads"),
    ("os", "system"),
    ("os", "popen"),
}


def audit_git_secrets() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    for f in tracked:
        assert not f.startswith("build/"), f"Build artifact tracked in git: {f}"
        assert f != ".env" and not re.match(r"^\.env\.(?!example$)", f), f"Secret env file tracked: {f}"

    for ignore_file in (".gitignore", ".dockerignore"):
        txt = (REPO_ROOT / ignore_file).read_text(encoding="utf-8")
        assert ".env" in txt and ".env.*" in txt, f"{ignore_file} must ignore .env and .env.*"

    hist = subprocess.check_output(["git", "log", "-p", "--all"], cwd=REPO_ROOT, text=True, errors="replace")
    secret_hits = [
        (i + 1, line[:120])
        for i, line in enumerate(hist.splitlines())
        if re.search(r"(npg_|postgres(?:ql)?://|neon\.tech|DATABASE_URL=)", line, re.IGNORECASE)
        and "ep-example" not in line
        and "user:password" not in line
        and "<user>:<password>" not in line
    ]
    assert not secret_hits, f"Potential secret found in git history: {secret_hits}"
    print("[PASS] Secret & git history scan: 0 leaked credentials, .env/.env.* excluded.")


def audit_python_ast() -> None:
    py_files = sorted(SCRIPT_DIR.glob("*.py"))
    assert py_files, "No Python files found in research/scripts/"

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                    raise AssertionError(f"Banned call {node.func.id} in {py_path.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in BANNED_ATTR_CALLS:
                        raise AssertionError(f"Banned call {pair[0]}.{pair[1]} in {py_path.name}:{node.lineno}")
                    if node.func.value.id == "subprocess":
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                raise AssertionError(f"subprocess(..., shell=True) forbidden in {py_path.name}:{node.lineno}")

                # Check SQL calls (cur.execute, cur.executemany, execute_values_fn) use static literal strings
                sql_arg = None
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("execute", "executemany") and node.args:
                    sql_arg = node.args[0]
                elif isinstance(node.func, ast.Name) and node.func.id == "execute_values_fn" and len(node.args) >= 2:
                    sql_arg = node.args[1]

                if sql_arg is not None and isinstance(sql_arg, (ast.JoinedStr, ast.BinOp)):
                    raise AssertionError(f"Dynamic/interpolated SQL forbidden in {py_path.name}:{node.lineno}")

    print(f"[PASS] Python AST security audit: {len(py_files)} scripts verified clean (0 unsafe calls, 0 dynamic SQL).")


def audit_redaction_tls_and_resilience() -> None:
    sample_err = "FATAL: postgresql://neondb_owner:npg_SecretToken99@ep-test.neon.tech/neondb password=super_secret_pw"
    for fn in (upload_to_neon.redact_secrets, dashboard.redact_secrets):
        masked = fn(sample_err)
        assert "npg_SecretToken99" not in masked, f"Token leaked after redaction: {masked}"
        assert "super_secret_pw" not in masked, f"Password leaked after redaction: {masked}"
        assert "neondb_owner" not in masked, f"Username leaked after redaction: {masked}"

    for bad_url in (
        "postgresql://user:pass@host/db?sslmode=disable",
        "postgresql://user:pass@host/db?sslmode=allow",
        "postgresql://user:pass@host/db?sslmode=prefer",
        "http://host/db",
    ):
        for fn in (upload_to_neon.validate_neon_url, dashboard.validate_neon_url):
            try:
                fn(bad_url)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected insecure/invalid URL rejection for {bad_url}")

    assert upload_to_neon.validate_neon_url("postgresql://u:p@h.neon.tech/db?sslmode=require")

    # Malformed JSON/CSV resilience in dashboard
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        sim_dir = tmp_root / "data" / "simulated"
        sim_dir.mkdir(parents=True)
        (sim_dir / "run_summary.json").write_text("{broken json", encoding="utf-8")
        (sim_dir / "trades.csv").write_text("trade_id,price\nbad_int,bad_float\n", encoding="utf-8")
        assert dashboard.load_local_runs(tmp_root) == []
        summary, metrics, snaps, trades = dashboard.load_local_telemetry(tmp_root)
        assert summary == {} and metrics == [] and snaps == [] and trades == []

    print("[PASS] Secret redaction, TLS sslmode=require enforcement, and malformed JSON/CSV resilience verified.")


def audit_cpp_static_and_infra() -> None:
    cpp_files = list((REPO_ROOT / "src").rglob("*")) + list((REPO_ROOT / "include").rglob("*"))
    unsafe_re = re.compile(r"\b(system|popen|strcpy|sprintf|gets|reinterpret_cast|scanf|atoi|atof|atol|srand)\b|\bnew\s+|\bdelete\s+")
    hits = [
        (str(p.relative_to(REPO_ROOT)), i + 1, line.strip())
        for p in cpp_files
        if p.is_file()
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines())
        if unsafe_re.search(line)
    ]
    assert not hits, f"Unsafe C/C++ APIs detected: {hits}"

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER hftsim" in dockerfile, "Dockerfile runtime stage must run as non-root USER hftsim"

    ci_raw = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    ci_data = yaml.safe_load(ci_raw)
    assert ci_data.get("permissions", {}).get("contents") == "read", "CI must enforce permissions: contents: read"
    for job in ci_data.get("jobs", {}).values():
        for step in job.get("steps", []):
            run_block = step.get("run", "")
            assert "${{ github.event." not in run_block, f"Untrusted event interpolation in CI run block: {run_block}"

    print("[PASS] C++ static API scan, Dockerfile non-root hardening, and CI least-privilege checks verified.")


def main() -> int:
    audit_git_secrets()
    audit_python_ast()
    audit_redaction_tls_and_resilience()
    audit_cpp_static_and_infra()
    return 0


if __name__ == "__main__":
    sys.exit(main())
