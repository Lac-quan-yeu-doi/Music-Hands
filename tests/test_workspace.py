from pathlib import Path

import pytest

from music_hands.cli import main
from music_hands.core.workspace import WORKSPACE_ROOT, workspace_output


def test_output_paths_are_resolved_from_code_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(WORKSPACE_ROOT.parent)
    assert workspace_output(Path("artifacts/poses")) == WORKSPACE_ROOT / "artifacts" / "poses"
    with pytest.raises(ValueError, match="inside the code workspace"):
        workspace_output(Path("../artifacts/poses"))
    with pytest.raises(ValueError, match="inside the code workspace"):
        workspace_output(WORKSPACE_ROOT.parent / "poses")


def test_guided_collector_rejects_output_outside_workspace(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as error:
        main(["data", "collect", "--dataset", "../artifacts/poses"])
    assert error.value.code == 1
    assert "inside the code workspace" in capsys.readouterr().err
