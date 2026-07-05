#!/usr/bin/env python3
import argparse
import os
import sys


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tasks.SGMD_eval.descriptor_extraction import Experiment
from tasks.SGMD_eval.option import Option


def main():
    parser = argparse.ArgumentParser(
        description="Extract global SGMD descriptors from a sequence."
    )
    parser.add_argument("config", help="Path to an evaluation YAML config.")
    args = parser.parse_args()
    experiment = Experiment(Option(os.path.abspath(args.config)))
    experiment.run()


if __name__ == "__main__":
    main()
