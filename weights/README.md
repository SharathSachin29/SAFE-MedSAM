# Place or symlink authorized local checkpoints here (gitignored):
#
#   weights/
#     medsam_vit_b.pth               # Official MedSAM ViT-B (Apache 2.0, 375,049,145 B)
#     cardiac/
#       fold_D_seed42/
#         locator_best.pth
#         adapter_LV_best.pth
#         adapter_MYO_best.pth
#         adapter_RV_best.pth
#     prostate/
#       box_locator_BIDMC.pth
#       prostate_BIDMC/
#         adapter_best.pth
#
# Or override locations via environment variables in `.env` (see `.env.example`).
# Verify hashes with: python scripts/verify_checkpoints.py
