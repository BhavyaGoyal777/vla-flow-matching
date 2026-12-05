# ============================================================
# HOW THIS FILE WORKS
# ============================================================
# 1. Importing this package does not create or download a model.
# 2. The backbone module later maps image pairs and text to [B,N,960] context.
# 3. The policy combines that context with [B,8] state and [B,H,7] actions;
#    the expert predicts a velocity with the same action shape.
# 4. Flow matching trains the velocity against action-minus-noise or integrates
#    it from noise to data. This file only marks that module grouping.
# ============================================================
"""Pretrained visual-language features and a new action expert."""
