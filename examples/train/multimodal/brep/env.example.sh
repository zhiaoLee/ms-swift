#!/usr/bin/env bash
# Copy to env.sh, fill in the values, then: source env.sh
#
# With the *vendored* UV-Net backbone (swift/model/models/uvnet/) you only need to
# point at the pretrained MFCAD checkpoint and tell the template where the .bin files
# live. No external UV-Net repo / adapter class is required.

# --- Pretrained MFCAD UV-Net checkpoint (stage-1 weights) ---
# Loaded into model.brep_encoder on the FIRST B-Rep run (when the base model has no
# model.brep_* tensors yet). Defaults already handle the PyTorch-Lightning layout
# (keys under `state_dict`, prefixed with `model.`).
export BREP_UVNET_CKPT="${BREP_UVNET_CKPT:-/workspace/checkpoints/uvnet_mfcad/best.ckpt}"

# --- B-Rep .bin path remapping (the supplied JSONL embeds remote paths) ---
# The dataset references /root/ai/ms-swift/datas/breps/*.bin. Point BREP_DATA_ROOT at the
# local directory holding those .bin files (basename lookup when the literal path is
# missing), OR do an exact prefix rewrite with the two PREFIX vars below.
export BREP_DATA_ROOT="${BREP_DATA_ROOT:-/workspace/datas/breps}"
# export BREP_PATH_PREFIX_FROM="/root/ai/ms-swift/datas/breps"
# export BREP_PATH_PREFIX_TO="/workspace/datas/breps"

# --- Datasets ---
export BREP_DATASET="${BREP_DATASET:-/workspace/datas/brepdata_traindata_133k_zh_swift.jsonl}"

# --- Optional overrides (defaults shown; the vendored UV-Net needs none of these) ---
# export BREP_NUM_TOKENS=64            # number of B-Rep tokens per CAD part
# export BREP_RESAMPLER_HEADS=8
# export BREP_PROJECTOR_HIDDEN_DIM=1024
# export BREP_ENCODER_OUTPUT_DIM=192   # vendored UV-Net per-face feature dim (node 64 + graph 128)
# export BREP_FREEZE_BATCHNORM=true    # keep pretrained UV-Net BatchNorm running stats frozen
#
# To use your OWN (non-vendored) UV-Net backbone instead of the bundled one:
# export PYTHONPATH="/path/to/UV-Net:${PYTHONPATH:-}"
# export BREP_ENCODER_CLASS="your_uvnet_adapter:Backbone"   # returns [total_faces, dim]
# export BREP_ENCODER_OUTPUT_DIM=<dim>
