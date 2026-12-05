# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Importing this package makes no optimizer or simulator run.
# 2. trainer.py takes config and demonstration batches, accumulates masked
#    action error, updates allowed weights and saves a checkpoint with scales.
# 3. evaluate.py loads that checkpoint, turns current LIBERO observations into
#    the same input shapes, repeatedly samples action chunks and records task
#    outcomes. This initializer has no computations beyond package setup.
# ============================================================
"""Training and evaluation for the independently trained policy."""
