"""The upstream backend resolves its fixtures from a different workspace than Pixi."""

import subprocess
from pathlib import Path

from flatppl_testsuite.formats.hs3 import engines


def test_oracle_uses_testsuite_manifest_and_upstream_cwd(monkeypatch, tmp_path):
    upstream = tmp_path / "HS3TestSuite"
    upstream.mkdir()
    (upstream / "manifest.json").write_text('{"fixtures": []}')
    manifest = Path(__file__).resolve().parents[2] / "pixi.toml"
    monkeypatch.setenv("HS3SUITE", str(upstream))
    monkeypatch.delenv("FLATPPL_NO_ORACLE", raising=False)
    monkeypatch.setattr(engines.shutil, "which", lambda _: "/usr/bin/pixi")

    def fake_run(command, *, cwd, **_kwargs):
        assert cwd == upstream
        assert command[command.index("--manifest-path") + 1] == str(manifest)
        return subprocess.CompletedProcess(command, 0, stdout="[0.0, 0.5]", stderr="")

    monkeypatch.setattr(engines.subprocess, "run", fake_run)
    assert engines.run_oracle("roofit", "rf101_basics") == [0.0, 0.5]
