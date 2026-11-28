#!/usr/bin/env bash
# =============================================================================
#  record_tilted_board.sh - tilted-whiteboard WIPING demonstrations (proposal v0.3, N11)
#
#  Condition matrix : angle (0, 30, 50 deg) x marker colour (green, black, red, blue)
#  Episodes         : EPS_PER_CONDITION per (angle, colour) session
#  Task string      : "Wipe the marks off the whiteboard ang:<deg> col:<colour>"
#                     The ang/col tags are stripped before training with
#                     hpi_build_wiping_variants.py --strip_task_tags ang col
#
#  Run after `conda activate lerobot`, from the repo root. Required env vars:
#    HF_USER, DATA_ROOT (absolute path), ROBOT_ID, FOLLOWER_PORT, LEADER_PORT, CAMS,
#    EPS_PER_CONDITION
#  Optional env vars:
#    EPISODE_TIME_S (default 45), RESET_TIME_S (default 60)   - same as record_wiping.sh
#    CONTACT_ON_N, CONTACT_OFF_N  - live contact detection thresholds (N); off if unset
#    PRESS_AXIS_SIGN (default 1)  - flip to -1 if pressing reads negative
#
#  Progress is kept in $DATA_ROOT/tilted_wipe_${ROBOT_ID}.sessions_done; re-running
#  the script skips sessions listed there.
#
#  Keyboard controls during recording (lerobot-record):
#    Right arrow : finish episode early (keep it)
#    Left arrow  : discard + re-record current episode
#    Esc         : stop session early
# =============================================================================
set -uo pipefail

for var in HF_USER DATA_ROOT ROBOT_ID FOLLOWER_PORT LEADER_PORT CAMS EPS_PER_CONDITION; do
    if [[ -z "${!var:-}" ]]; then
        echo "ERROR: environment variable $var is not set" >&2
        exit 1
    fi
done
if [[ "$DATA_ROOT" != /* ]]; then
    echo "ERROR: DATA_ROOT must be an absolute path (a quoted ~ is not expanded, see E022)" >&2
    exit 1
fi

EPISODE_TIME_S="${EPISODE_TIME_S:-45}"
RESET_TIME_S="${RESET_TIME_S:-60}"
PRESS_AXIS_SIGN="${PRESS_AXIS_SIGN:-1}"

ANGLES=(0 30 50)
COLOURS=(green black red blue)

REPO_ID="${HF_USER}/tilted_wipe_${ROBOT_ID}"
ROOT="${DATA_ROOT}/tilted_wipe_${ROBOT_ID}"
PROGRESS_FILE="${DATA_ROOT}/tilted_wipe_${ROBOT_ID}.sessions_done"
N_SESSIONS=$(( ${#ANGLES[@]} * ${#COLOURS[@]} ))

CONTACT_ARGS=()
if [[ -n "${CONTACT_ON_N:-}" ]]; then
    CONTACT_ARGS+=(--contact_on_threshold_n="${CONTACT_ON_N}")
    [[ -n "${CONTACT_OFF_N:-}" ]] && CONTACT_ARGS+=(--contact_off_threshold_n="${CONTACT_OFF_N}")
fi

mkdir -p "$DATA_ROOT"
touch "$PROGRESS_FILE"

run_session() {
    local num=$1 angle=$2 colour=$3
    local session_id="ang:${angle} col:${colour}"

    if grep -qxF "$session_id" "$PROGRESS_FILE"; then
        printf "  Session %2d/%d  %-18s already recorded, skipping\n" "$num" "$N_SESSIONS" "$session_id"
        return 0
    fi

    local resume_flag=()
    [[ -d "$ROOT" ]] && resume_flag=(--resume=true)

    local task="Wipe the marks off the whiteboard ang:${angle} col:${colour}"

    echo ""
    echo "------------------------------------------------------------------------"
    printf "  SESSION %2d / %d   board angle: %s deg   colour: %s\n" "$num" "$N_SESSIONS" "$angle" "$(printf %s "$colour" | tr a-z A-Z)"
    printf "  Episodes: %s  (episode %s s, reset %s s)\n" "$EPS_PER_CONDITION" "$EPISODE_TIME_S" "$RESET_TIME_S"
    echo "  Keep the same across episodes: mark template, eraser orientation, lighting."
    echo "  Wipe the board clean and redraw during each reset window."
    echo "------------------------------------------------------------------------"
    read -rp "  Set the board to ${angle} deg, draw the marks in ${colour}, then press Enter ... "

    if lerobot-record \
        --robot.type=so101_follower \
        --robot.port="$FOLLOWER_PORT" \
        --robot.id="$ROBOT_ID" \
        --robot.cameras="$CAMS" \
        --teleop.type=so101_leader \
        --teleop.port="$LEADER_PORT" \
        --teleop.id=leader \
        --enable_torque_estimator=true \
        --estimation_method=ekf \
        --press_axis_sign="$PRESS_AXIS_SIGN" \
        ${CONTACT_ARGS[@]+"${CONTACT_ARGS[@]}"} \
        --dataset.repo_id="$REPO_ID" \
        --dataset.root="$ROOT" \
        --dataset.fps=30 \
        --dataset.episode_time_s="$EPISODE_TIME_S" \
        --dataset.reset_time_s="$RESET_TIME_S" \
        --dataset.num_episodes="$EPS_PER_CONDITION" \
        --dataset.single_task="$task" \
        --dataset.push_to_hub=false \
        --display_data=true \
        ${resume_flag[@]+"${resume_flag[@]}"}; then
        echo "$session_id" >> "$PROGRESS_FILE"
        echo "  Session ${num}/${N_SESSIONS} done: ${session_id}"
    else
        echo "  Session ${num}/${N_SESSIONS} FAILED (not marked done): ${session_id}" >&2
        read -rp "  Press Enter to continue with the next session, or Ctrl-C to stop ... "
    fi
}

echo ""
echo "========================================================================"
echo "  TILTED WHITEBOARD WIPING - DATA COLLECTION"
echo "  Robot   : ${ROBOT_ID} on ${FOLLOWER_PORT}, leader on ${LEADER_PORT}"
echo "  Dataset : ${REPO_ID}"
echo "  Root    : ${ROOT}"
echo "  Matrix  : angles ${ANGLES[*]} deg x colours ${COLOURS[*]} x ${EPS_PER_CONDITION} episodes"
echo "  Estimator: ekf   press_axis_sign: ${PRESS_AXIS_SIGN}   contact: ${CONTACT_ON_N:-off}"
echo "------------------------------------------------------------------------"
echo "  PRE-RECORD CHECKLIST"
echo "  [ ] Board angle blocks ready for 0 / 30 / 50 deg (checked with phone level)"
echo "  [ ] ArUco markers on the four board corners"
echo "  [ ] Both cameras see the whole board at 50 deg"
echo "  [ ] Eraser face clean; markers recapped after drawing"
echo "  [ ] Lighting constant"
echo "  [ ] Arm still in free space at start-up (contact rezero uses the first 0.3 s)"
echo "========================================================================"
read -rp "  Checklist confirmed. Press Enter to begin ... "

num=0
for angle in "${ANGLES[@]}"; do
    for colour in "${COLOURS[@]}"; do
        num=$(( num + 1 ))
        run_session "$num" "$angle" "$colour"
    done
done

echo ""
echo "  Done. Sessions recorded: $(wc -l < "$PROGRESS_FILE") / ${N_SESSIONS}"
echo "  Next: screen demos (coverage, press-force curve), then build V0 / V4:"
echo "    PYTHONPATH=\$(pwd)/src python scripts/hpi_build_wiping_variants.py \\"
echo "      --robot_id ${ROBOT_ID} --src_repo_id ${REPO_ID} --src_root ${ROOT} \\"
echo "      --variants_root ${DATA_ROOT}/variants/tilted_wipe --variants V0 V4 --strip_task_tags ang col"
