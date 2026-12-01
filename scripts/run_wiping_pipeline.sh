#!/usr/bin/env bash
# =============================================================================
#  run_wiping_pipeline.sh — build variants then train all 4 ACT wiping models
#
#  Stage 1: Build V0/V1/V2/V3 datasets from hpi_wiping source (8-8-5 Hz)
#  Stage 2: Train ACT sequentially — V0 → V1 → V2 → V3 (100K steps each)
#
#  Usage:
#    bash scripts/run_wiping_pipeline.sh [--skip-variants] [--skip-training]
#    bash scripts/run_wiping_pipeline.sh --variants-only
#    bash scripts/run_wiping_pipeline.sh --training-only
#
#  Logs: outputs/wiping_pipeline.log (tee'd to terminal)
#  Each training run also logs to outputs/train/wiping_{V}/train.log
# =============================================================================
set -uo pipefail

SKIP_VARIANTS=0
SKIP_TRAINING=0

for arg in "$@"; do
    case "$arg" in
        --skip-variants)   SKIP_VARIANTS=1 ;;
        --skip-training)   SKIP_TRAINING=1 ;;
        --variants-only)   SKIP_TRAINING=1 ;;
        --training-only)   SKIP_VARIANTS=1 ;;
        *) echo "Unknown arg: $arg"; exit 1 ;;
    esac
done

VARIANTS_ROOT="${HOME}/datasets/hpi_experiment/wiping_variants"
SRC_ROOT="${HOME}/datasets/hpi_experiment/wiping"
LOG="${PWD}/outputs/wiping_pipeline.log"

mkdir -p outputs

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "========================================================="
log "  WIPING PIPELINE — variants + ACT training"
log "  Branch: $(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
log "  Variants root : $VARIANTS_ROOT"
log "  Source root   : $SRC_ROOT"
log "========================================================="

# ─────────────────────────────────────────────────────────────────
#  STAGE 1 — Build variant datasets
# ─────────────────────────────────────────────────────────────────

if [[ "$SKIP_VARIANTS" -eq 0 ]]; then
    log ""
    log "━━━ STAGE 1: Building variant datasets (V0/V1/V2/V3) ━━━━━━━━"
    log "  LPF: velocity=8 Hz / acceleration=8 Hz / current=5 Hz"
    log ""

    conda run --no-capture-output -n lerobot \
        python scripts/hpi_build_wiping_variants.py \
            --robot_id my_arm_002 \
            --src_root "$SRC_ROOT" \
            --variants_root "$VARIANTS_ROOT" \
            --variants V0 V1 V2 V3 \
            --skip_existing \
        2>&1 | tee -a "$LOG"

    EXIT_CODE=${PIPESTATUS[0]}
    if [[ "$EXIT_CODE" -ne 0 ]]; then
        log "ERROR: variant builder exited with code $EXIT_CODE — aborting pipeline"
        exit "$EXIT_CODE"
    fi

    log ""
    log "✅  Stage 1 complete — all variants built at $VARIANTS_ROOT"
else
    log "  ⏭  Stage 1 skipped (--skip-variants or --training-only)"
fi

# ─────────────────────────────────────────────────────────────────
#  STAGE 2 — Train ACT on each variant
# ─────────────────────────────────────────────────────────────────

if [[ "$SKIP_TRAINING" -eq 0 ]]; then
    log ""
    log "━━━ STAGE 2: ACT training (V0 → V1 → V2 → V3) ━━━━━━━━━━━━━━"
    log "  100K steps each  ·  chunk_size=100  ·  batch=8  ·  cuda"
    log ""

    mkdir -p outputs/train_logs

    for VARIANT in V0 V1 V2 V3; do
        DATASET_ROOT="${VARIANTS_ROOT}/${VARIANT}"
        OUTPUT_DIR="outputs/train/wiping_${VARIANT}"
        TRAIN_LOG="outputs/train_logs/wiping_${VARIANT}.log"

        if [[ -d "$OUTPUT_DIR" ]]; then
            log "  ⏭  $VARIANT output dir already exists ($OUTPUT_DIR) — skipping"
            log "      (delete it first if you want to retrain from scratch)"
            continue
        fi

        log ""
        log "── Training $VARIANT ─────────────────────────────────────────"
        log "   dataset: $DATASET_ROOT"
        log "   output : $OUTPUT_DIR"
        log "   started: $(date)"

        # NOTE: do NOT mkdir $OUTPUT_DIR — lerobot-train requires it to not exist
        conda run --no-capture-output -n lerobot \
            lerobot-train \
                --policy.type=act \
                --policy.chunk_size=100 \
                --policy.n_action_steps=100 \
                --policy.device=cuda \
                --policy.push_to_hub=false \
                --batch_size=8 \
                --steps=100000 \
                --log_freq=500 \
                --eval_freq=0 \
                --dataset.repo_id="ecappiell/hpi_wiping_${VARIANT}" \
                --dataset.root="${DATASET_ROOT}" \
                --output_dir="${OUTPUT_DIR}" \
            2>&1 | tee -a "$LOG" | tee "${TRAIN_LOG}"

        EXIT_CODE=${PIPESTATUS[0]}
        if [[ "$EXIT_CODE" -ne 0 ]]; then
            log "ERROR: training $VARIANT exited with code $EXIT_CODE"
            log "       Continuing with next variant …"
        else
            log "✅  $VARIANT training complete — $(date)"
        fi
    done

    log ""
    log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    log "✅  PIPELINE COMPLETE"
    log "   Checkpoints: outputs/train/wiping_{V0,V1,V2,V3}/"
    log "   Full log   : $LOG"
    log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
else
    log "  ⏭  Stage 2 skipped (--skip-training or --variants-only)"
fi
