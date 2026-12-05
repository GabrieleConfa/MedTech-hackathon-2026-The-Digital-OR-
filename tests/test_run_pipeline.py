"""Tests of scripts/run_pipeline.py that run without a GPU, WSL or SAM 3 (CPU only, a few seconds)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts" / "run_pipeline.py")
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)


def test_parse_prompts_ids_scores_and_duplicates():
    items = rp.parse_prompts("robotic arm, White Box\nsurgical table=0.3; robotic arm\n# comment\n", 0.5)
    assert [i["id"] for i in items] == ["robotic_arm", "white_box", "surgical_table"]
    assert [i["score"] for i in items] == [0.5, 0.5, 0.3]
    assert items[2]["prompt"] == "surgical table"


@pytest.mark.parametrize("bad", ["arm=abc", "arm=1.5", "arm=0"])
def test_parse_prompts_rejects_bad_scores(bad):
    with pytest.raises(rp.PipelineError):
        rp.parse_prompts(bad, 0.5)


def test_to_wsl_path():
    assert rp.to_wsl_path(r"C:\File\My Video.mov") == "/mnt/c/File/My Video.mov"
    assert rp.to_wsl_path("D:/data/x") == "/mnt/d/data/x"
    assert rp.to_wsl_path("/home/me/x") == "/home/me/x"


def _args(tmp_path, *extra):
    video = tmp_path / "room video.mov"
    video.write_bytes(b"")
    prompts = tmp_path / "p.txt"
    prompts.write_text("robotic arm, white box", encoding="utf-8")
    return rp.parse_args(["--video", str(video), "--prompts", str(prompts), "--out", str(tmp_path / "runs"),
                          *extra])


def test_wsl_command_quotes_paths_and_adds_pixi(tmp_path):
    a = _args(tmp_path, "--backend", "wsl", "--aruco", "15", "--fps", "2")
    rp.resolve_fps(a)
    cmd, data_dir = rp.reconstruction_command(a, "room_1")
    assert cmd[:4] == ["wsl.exe", "-e", "bash", "-lc"]
    script = cmd[4]
    assert script.startswith('export PATH="$HOME/.pixi/bin:$PATH";')
    assert "'/mnt/" in script and "room video.mov'" in script        # space survives quoting
    assert "bash ./pipeline_v2_processed.sh " in script   # no exec bit needed in the clone
    assert "--aruco 15" in script and " 30000 2 --name room_1" in script
    assert data_dir.endswith("/src/virtual_or_pipeline/data/room_1")


def test_local_command(tmp_path):
    a = _args(tmp_path, "--backend", "local", "--fps", "1.5")
    rp.resolve_fps(a)
    cmd, _ = rp.reconstruction_command(a, "r")
    assert cmd[0] == "bash" and cmd[1].endswith("pipeline_v2_processed.sh") and "1.5" in cmd


def test_dry_run_end_to_end(tmp_path, capsys):
    video = tmp_path / "room.mov"
    video.write_bytes(b"")
    code = rp.main(["--video", str(video), "--prompt-text", "robotic arm, white box", "--dry-run",
                    "--backend", "wsl", "--out", str(tmp_path / "runs"), "--name", "t"])
    out = capsys.readouterr().out
    assert code == 0, out
    stages = [json.loads(line[11:])["stage"] for line in out.splitlines() if line.startswith("@@PROGRESS ")]
    assert stages == ["reconstruction", "cleanup", "segmentation", "segmentation", "segmentation",
                      "highlights", "done"]
    result = json.loads((tmp_path / "runs" / "t" / "result.json").read_text(encoding="utf-8"))
    assert result["dry_run"] is True and result["objects"] == ["robotic_arm", "white_box"]


def test_safe_name_keeps_one_plain_folder_name():
    assert rp.safe_name("../my room; rm -rf") == "my_room_rm_-rf"
    assert rp.safe_name("C:\\a\\b") == "C_a_b"
    assert rp.safe_name("???") == "run"


def test_portable_paths_are_relative_to_the_repo(tmp_path):
    assert rp.portable(rp.REPO / "outputs" / "runs" / "a" / "x.ply") == "outputs/runs/a/x.ply"
    assert rp.portable(tmp_path / "x.ply") == str((tmp_path / "x.ply").resolve())   # outside


def test_result_json_relative_and_result_line_absolute(tmp_path, capsys, monkeypatch):
    # Treat tmp_path as the repo root, so the run folder lies "inside the repo".
    monkeypatch.setattr(rp, "REPO", tmp_path.resolve())
    video = tmp_path / "room.mov"
    video.write_bytes(b"")
    code = rp.main(["--video", str(video), "--prompt-text", "arm", "--dry-run", "--backend", "wsl",
                    "--out", str(tmp_path / "runs"), "--name", "my run/1"])
    out = capsys.readouterr().out
    assert code == 0, out
    on_disk = json.loads((tmp_path / "runs" / "my_run_1" / "result.json").read_text(encoding="utf-8"))
    assert on_disk["run_dir"] == "runs/my_run_1"
    assert on_disk["ply"] == "runs/my_run_1/cleanup/scene_clean.ply"
    line = next(x for x in out.splitlines() if x.startswith("@@RESULT "))
    assert Path(json.loads(line[9:])["ply"]).is_absolute()


def test_existing_reconstruction_folder_is_refused(tmp_path, capsys, monkeypatch):
    # The teammate pipeline would write to data/<name>_2 and the copy would take the old folder.
    monkeypatch.setattr(rp, "PIPELINE_DIR", tmp_path / "pipe")
    (tmp_path / "pipe" / "data" / "t").mkdir(parents=True)
    video = tmp_path / "room.mov"
    video.write_bytes(b"")
    code = rp.main(["--video", str(video), "--prompt-text", "arm", "--backend", "local",
                    "--fps", "2", "--out", str(tmp_path / "runs"), "--name", "t"])
    assert code == 1
    assert "already exists" in capsys.readouterr().out


def test_errors_are_reported_not_raised(tmp_path, capsys):
    code = rp.main(["--video", str(tmp_path / "missing.mov"), "--prompt-text", "arm",
                    "--out", str(tmp_path / "runs"), "--name", "x"])
    assert code == 1
    assert "@@ERROR" in capsys.readouterr().out


def test_stream_splits_crlf_and_throttles_redraws(tmp_path):
    # \r\n split across writes, bare \r progress redraws, and a last line without newline.
    code = ("import sys, time\n"
            "w = sys.stdout.buffer.write\n"
            "w(b'a\\r\\nb\\r'); sys.stdout.flush(); time.sleep(0.3)\n"
            "w(b'\\nprog 1\\rprog 2\\rprog 3\\rc\\r\\nlast'); sys.stdout.flush()\n")
    lines = []
    original = rp.R.line
    rp.R.line = lines.append
    try:
        rp.run_streamed([sys.executable, "-c", code], tmp_path, "t")
    finally:
        rp.R.line = original
    text = [line for line in lines if not line.startswith("[t] $ ")]
    assert text[:2] == ["[t] a", "[t] b"]
    assert "[t] c" in text and text[-1] == "[t] last"
    assert sum(line.startswith("[t] prog") for line in text) == 1   # redraws throttled to one


def test_cancel_file_stops_the_stage(tmp_path):
    (tmp_path / "CANCEL").write_text("x")
    with pytest.raises(rp.Cancelled):
        rp.run_streamed([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, "t")
