"""End-to-end JSON worker checks on the frozen full terrain, without ROS."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from planner.mppi_planner.plan_manage.resources import FROZEN


def main():
    """命令行入口：启动交互进程并做重复目标/取消冒烟检查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FROZEN / "map.npz", folder / "map.npz")
    start = [1.8013242125, 4.7978769976, 0.45]
    log = (folder / "stderr.log").open("w")
    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "planner.mppi_planner.plan_manage.virtual_worker",
            "--folder",
            str(folder),
            "--checkpoint",
            str(FROZEN / "epoch_30.pt"),
            "--start",
            *map(str, start),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
    )

    def request(message):
        """向交互进程 stdin 写入一条 JSON 请求。"""
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        result = json.loads(process.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    try:
        ready = json.loads(process.stdout.readline())
        assert ready["ready"] and ready["epoch"] == 30
        first = request(dict(goal=[1.0, -7.701920612, 0.45], seq=1))
        for _ in range(15):
            first = request({})
        assert np.linalg.norm(first["velocity"]) > 0.1
        before = dict(first)
        # The response includes one integration step after replacing the goal.
        # It can decelerate, but must retain position and velocity continuity.
        moved = request(dict(goal=start, seq=2))
        velocity_jump = np.linalg.norm(np.array(moved["velocity"]) - before["velocity"])
        assert velocity_jump <= 0.060001
        assert np.linalg.norm(np.array(moved["position"]) - before["position"]) <= 0.080001
        counter = moved["encode_count"]
        cancelled = request(dict(action="cancel"))
        for _ in range(80):
            if np.linalg.norm(cancelled["velocity"]) == 0.0:
                break
            cancelled = request({})
        assert not cancelled["active"] and np.linalg.norm(cancelled["velocity"]) == 0.0
        assert not cancelled["candidates"]
        reset = request(dict(action="reset"))
        np.testing.assert_array_equal(reset["position"], start)
        np.testing.assert_array_equal(reset["command"], 0.0)
        assert reset["status"] == "waiting_goal"
        bad = request(dict(goal=[1e6, 1e6, 0.45], seq=3))
        assert bad["status"] == "goal_rejected_high_cost" and not bad["active"]
        details = [json.loads(line) for line in (folder / "mppi_predictions.jsonl").read_text().splitlines()]
        report = dict(
            epoch=30,
            ipc_messages=len(details),
            retarget_velocity_change=float(velocity_jump),
            cancel_stopped=True,
            reset=True,
            invalid_goal_rejected=True,
            max_body_speed=float(max(np.linalg.norm(r["command"][:2]) for r in details)),
            retarget_solve_ms=moved["compute_ms"],
            cancelled_updates_infer=False,
            candidates_before_cancel=len(moved.get("candidates", [])),
        )
        # Reset and cancel do not issue new cost encodings. The final controller
        # value is inferred from the last active response, not idle timings.
        assert all(r["compute_ms"] == 0.0 for r in details if r["status"] == "cancelled")
        assert all(r["encode_count"] == counter for r in details if r["status"] == "cancelled")
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        process.stdin.close()
        process.wait(timeout=10)
        log.close()


if __name__ == "__main__":
    main()
