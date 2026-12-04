# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Importing the top-level package runs no learning or simulation.
# 2. A caller loads configuration, asks the data module for current images,
#    text, [B,8] state and [B,H,7] actions, then passes them to the model.
# 3. Training uses predicted action directions to update weights; evaluation
#    samples chunks from saved weights and executes them in LIBERO. This file
#    only marks the package boundary and exports no extra processing logic.
# ============================================================
"""An independently trained, conditional-flow-matching robot policy."""
