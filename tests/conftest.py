# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Pytest imports this file before executing the tests.
# 2. Its session-start hook tells PyTorch to use one CPU thread. Small matrices
#    then avoid thread startup overhead and complete quickly.
# 3. The setting applies to the backbone, action, flow and data tests; this
#    file supplies no tensors or expected results itself.
# ============================================================
import torch


def pytest_sessionstart(session):
    torch.set_num_threads(1)
