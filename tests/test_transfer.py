import json

from smell.transfer import run_transfer_task


def test_transfer_tasks_remain_not_run_without_external_data(tmp_path):
    for task in ("dravnieks_1985", "keller_2016"):
        result = run_transfer_task(task, None, None, out_dir=tmp_path)
        assert result["status"] == "Not run"
        assert "not been supplied" in result["reason"]
        assert json.loads((tmp_path / f"{task}.json").read_text())["status"] == "Not run"
