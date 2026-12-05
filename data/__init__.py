# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Importing this package does not load LIBERO videos or simulator libraries.
# 2. Callers use libero.py to select task episodes, split complete recordings,
#    compute training-only mean/std values, and index frame t with actions
#    t through t+H-1 without crossing an episode end.
# 3. That module returns image/text lists plus state [B,8], action [B,H,7]
#    and validity mask [B,H] batches for training or inspection. This file
#    has no executable data transformations of its own.
# ============================================================
"""Episode-safe LIBERO data loading; simulator dependencies are imported lazily."""
