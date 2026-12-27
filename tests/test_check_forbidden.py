import pytest

import check_forbidden
from check_forbidden import find_forbidden, main


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    # настоящий .env репозитория не читается; переменные, выставленные load_dotenv, откатываются
    monkeypatch.setattr(check_forbidden, "ROOT", tmp_path)
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", "")
    monkeypatch.delenv("FORBIDDEN_PATTERNS_FILE")


def test_finds_pattern(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("ok\nhost internal-xyz.local\n")
    hits = find_forbidden([f], [r"internal-\w+\.local"])
    assert hits == [(f, 2, "#0")]


def test_pattern_number_counts_patterns(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("beta here\n")
    assert find_forbidden([f], ["alpha", "beta"]) == [(f, 1, "#1")]


def test_binary_file_skipped(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"\xff\xfe\x00SECRET1\x80")
    assert find_forbidden([f], ["SECRET"]) == []


def test_cli_exit_code(tmp_path, monkeypatch):
    pats = tmp_path / "p.txt"
    pats.write_text("SECRET\\d+\n")
    f = tmp_path / "a.py"
    f.write_text("x = 'SECRET42'\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(pats))
    assert main([str(f)]) == 1


def test_cli_does_not_print_match_or_pattern(tmp_path, monkeypatch, capsys):
    pats = tmp_path / "p.txt"
    pats.write_text("# comment\n\nSECRET\\d+\n")
    f = tmp_path / "a.py"
    f.write_text("x = 'SECRET42'\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(pats))
    assert main([str(f)]) == 1
    out = capsys.readouterr()
    text = out.out + out.err
    assert "SECRET" not in text
    assert f"{f}:1: #0" in text


def test_cli_without_patterns_file_passes(tmp_path, monkeypatch):
    monkeypatch.delenv("FORBIDDEN_PATTERNS_FILE", raising=False)
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    assert main([str(f)]) == 0


def test_cli_invalid_regex_exits_2_without_leak(tmp_path, monkeypatch, capsys):
    pats = tmp_path / "p.txt"
    pats.write_text("ok\nLEAKME(unclosed\n")
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(pats))
    assert main([str(f)]) == 2
    out = capsys.readouterr()
    assert "LEAKME" not in out.out + out.err
    assert "#1" in out.err


def test_cli_missing_patterns_file_exits_2(tmp_path, monkeypatch):
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(tmp_path / "nope.txt"))
    assert main([str(f)]) == 2


def test_cli_reads_patterns_path_from_dotenv(tmp_path, monkeypatch):
    pats = tmp_path / "p.txt"
    pats.write_text("SECRET\\d+\n")
    env = tmp_path / ".env"
    env.write_text(f"FORBIDDEN_PATTERNS_FILE={pats}\n")
    f = tmp_path / "a.py"
    f.write_text("x = 'SECRET42'\n")
    monkeypatch.delenv("FORBIDDEN_PATTERNS_FILE", raising=False)
    assert main([str(f)], env_file=env) == 1


def test_cli_environment_wins_over_dotenv(tmp_path, monkeypatch):
    pats = tmp_path / "p.txt"
    pats.write_text("NOPE\n")
    env = tmp_path / ".env"
    env.write_text(f"FORBIDDEN_PATTERNS_FILE={tmp_path / 'missing.txt'}\n")
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(pats))
    assert main([str(f)], env_file=env) == 0


def test_cli_empty_patterns_file_warns(tmp_path, monkeypatch, capsys):
    pats = tmp_path / "p.txt"
    pats.write_text("# only comment\n\n")
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(pats))
    assert main([str(f)], env_file=tmp_path / "none.env") == 0
    assert "WARNING" in capsys.readouterr().err
