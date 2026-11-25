"""CostNav-MPPI deployment and offline validation commands."""

import argparse
import runpy
import sys


COMMANDS = {
    "gazebo": "planner.mppi_planner.plan_manage.gazebo",
    "interactive": "planner.mppi_planner.plan_manage.interactive",
    "evaluate": "planner.mppi_planner.scripts.evaluate",
    "report": "planner.mppi_planner.scripts.report",
}


def main():
    """命令行分发：运行 gazebo、interactive、evaluate 或 report 子命令。"""
    parser = argparse.ArgumentParser(description="CostNav-MPPI：在线导航与独立离线验证")
    parser.add_argument("command", choices=COMMANDS, nargs="?")
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        return
    command = sys.argv[1]
    if command not in COMMANDS:
        parser.error("Unknown command: " + command)
    module = COMMANDS[command]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
