"""The direct MoT launcher must not alter legacy Accelerate configs."""
import subprocess
import sys
from pathlib import Path


def test_direct_launcher_parser_and_score_guard():
    root = Path(__file__).parents[1]
    command = [sys.executable, "scripts/train/launch_v2v.py",
        "configs/experiments/infer_mot_recovery1000_worldtrack49.yaml",
        "run.parse_args_only=true"]
    completed = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "[launch_v2v] direct" in completed.stdout
    assert "[MoT] parser passed" in completed.stdout
    rejected = subprocess.run(command+["train.score=1", "train.limit=1"],
        cwd=root, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "scoring requires full membership" in rejected.stderr
