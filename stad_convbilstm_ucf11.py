"""Convenience wrapper: run the STAD-ConvBi-LSTM training from D:/research.

Guarded so that importing this module does NOT start a training run.
"""

import os
import runpy


PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stad_project")
SCRIPT_PATH = os.path.join(PROJECT_DIR, "stad_convbilstm_ucf11.py")


def main():
    os.chdir(PROJECT_DIR)
    runpy.run_path(SCRIPT_PATH, run_name="__main__")


if __name__ == "__main__":
    main()
