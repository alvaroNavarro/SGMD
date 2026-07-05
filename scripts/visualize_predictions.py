#!/usr/bin/env python3
import os
import runpy


SCRIPT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "tasks",
        "SGMD_eval",
        "visualize.py",
    )
)


if __name__ == "__main__":
    runpy.run_path(SCRIPT, run_name="__main__")
