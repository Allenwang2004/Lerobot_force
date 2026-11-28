#!/usr/bin/env bash
# =============================================================================
#  record_wiping.sh — WHITEBOARD WIPING data collection
#
#  Condition matrix : 5 shapes × 4 colours × 3 episodes = 60 total
#  Dataset root     : ~/datasets/hpi_experiment/wiping/
#  Hub target       : ecappiell/hpi_wiping
#
#  Usage:
#    bash record_wiping.sh            # run all 20 sessions sequentially
#    OR copy-paste individual blocks  # run a single session in isolation
#
#  Keyboard controls during recording (lerobot-record):
#    →  Right arrow  : finish episode early (keep it)
#    ←  Left arrow   : discard + re-record current episode
#    Esc             : stop session early
# =============================================================================
set -uo pipefail

# Camera JSON — shared across all sessions
CAMERAS='{"top": {"type": "opencv", "index_or_path": "/dev/video2", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}, "corner": {"type": "opencv", "index_or_path": "/dev/video0", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}}'

# ─────────────────────────────────────────────────────────────────────────────
#  run_session  <num> <shape> <colour> <ep_start> <n_eps>
#  Mode (create/resume) is computed automatically from START_SESSION.
# ─────────────────────────────────────────────────────────────────────────────
run_session() {
    local num=$1       # session number 1..20
    local shape=$2     # horiz | vert | tri | inv-tri | full
    local colour=$3    # green | black | red | blue
    local ep_start=$4  # 1-based index of first episode in this session
    local n_eps=$5     # number of episodes for this session

    # Skip sessions already recorded
    if (( num < START_SESSION )); then
        printf "  ⏭  Session %2d/20  shape:%-8s col:%-6s — already recorded, skipping\n" \
               "$num" "$shape" "$colour"
        return 0
    fi

    # CREATE only when session 1 runs with no existing dataset
    local mode="resume"
    [[ "$num" -eq 1 && "$START_SESSION" -eq 1 ]] && mode="create"

    local ep_end=$(( ep_start + n_eps - 1 ))
    local ep_list
    if   (( n_eps == 1 )); then ep_list="episode ${ep_start}"
    elif (( n_eps == 2 )); then ep_list="episodes ${ep_start} and ${ep_end}"
    elif (( n_eps == 3 )); then ep_list="episodes ${ep_start}, $((ep_start+1)) and ${ep_end}"
    else                        ep_list="episodes ${ep_start}–${ep_end}"
    fi

    local shape_label
    case "$shape" in
        horiz)   shape_label="HORIZONTAL LINE" ;;
        vert)    shape_label="VERTICAL LINE" ;;
        tri)     shape_label="TRIANGLE  △" ;;
        inv-tri) shape_label="INVERTED TRIANGLE  ▽" ;;
        full)    shape_label="FULL COVERAGE FILL" ;;
        *)       shape_label="${shape^^}" ;;
    esac

    local resume_flag=""
    [[ "$mode" == "resume" ]] && resume_flag="--resume=true"

    local tags="[\"wiping\", \"writing\", \"shape:${shape}\", \"col:${colour}\", \"whiteboard\", \"so101\"]"
    local task="Pick the eraser and wipe the marks off the whiteboard shape:${shape} col:${colour}"

    echo ""
    echo "┌─────────────────────────────────────────────────────────────────────┐"
    printf  "│  SESSION %2d / 20  ·  %-48s│\n" "$num" "${mode^^}"
    echo    "├─────────────────────────────────────────────────────────────────────┤"
    printf  "│  Shape    :  %-55s│\n" "$shape_label"
    printf  "│  Colour   :  %-55s│\n" "${colour^^}"
    printf  "│  Record   :  %d episodes  (%s of 60)%-26s│\n" "$n_eps" "$ep_list" ""
    echo    "├─────────────────────────────────────────────────────────────────────┤"
    echo    "│  KEEP THE SAME ACROSS ALL ${n_eps} EPISODES:                                │"
    echo    "│    · Same mark shape and approximate size each episode              │"
    echo    "│    · Deliberate, repeatable downward pressure on every pass         │"
    echo    "│    · Same eraser face orientation toward board                      │"
    echo    "│    · Wipe board clean + redraw during the 60 s reset window         │"
    echo    "├─────────────────────────────────────────────────────────────────────┤"
    printf  "│  Tags  :  wiping · writing · shape:%-5s · col:%-6s · so101      │\n" "$shape" "$colour"
    echo    "└─────────────────────────────────────────────────────────────────────┘"
    echo ""
    read -rp "  Draw a ${shape_label} in ${colour^^}, then press Enter to start recording ... "

    conda run --no-capture-output -n lerobot lerobot-record \
        --robot.type=so101_follower \
        --robot.port=/dev/ttyACM0 \
        --robot.id=my_arm_002 \
        --robot.cameras="$CAMERAS" \
        --teleop.type=so101_leader \
        --teleop.port=/dev/ttyACM1 \
        --teleop.id=leader \
        --enable_torque_estimator=true \
        --estimation_method=lpf \
        --dataset.repo_id=ecappiell/hpi_wiping \
        --dataset.root="${HOME}/datasets/hpi_experiment/wiping" \
        --dataset.fps=30 \
        --dataset.episode_time_s=45 \
        --dataset.reset_time_s=60 \
        --dataset.num_episodes="${n_eps}" \
        --dataset.single_task="${task}" \
        --dataset.tags="${tags}" \
        --dataset.push_to_hub=false \
        --display_data=true \
        ${resume_flag} || true

    echo ""
    echo "  ✓  Session ${num}/20 complete — ${n_eps} episode(s) recorded"
    echo "     Tags  : ${tags}"
    echo "     Task  : ${task}"
    echo ""
}

# ─────────────────────────────────────────────────────────────────────────────
#  STARTUP BANNER
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║          WHITEBOARD WIPING — DATA COLLECTION SESSION                ║"
echo "╠══════════════════════════════════════════════════════════════════════╣"
echo "║  Robot         : SO-101 Follower  robot_id=my_arm_002  /dev/ttyACM0 ║"
echo "║  Teleop        : SO-101 Leader    leader               /dev/ttyACM1 ║"
echo "║  Cameras       : top /dev/video2  ·  corner /dev/video0  640×480    ║"
echo "║  Control rate  : 30 Hz  |  Episode: 45 s  |  Reset: 60 s            ║"
echo "╠══════════════════════════════════════════════════════════════════════╣"
echo "║  ESTIMATOR CONFIGURATION                                             ║"
echo "║  Live method   : LPF  (--estimation_method=lpf)                     ║"
echo "║  LPF cutoffs   : velocity = 8 Hz  /  accel = 8 Hz  /  current = 5 Hz║"
echo "║  Offline recompute (variant builder): 30 Hz @ 8/8/5 Hz              ║"
echo "║  Friction cal  : auto-loaded  my_arm_002_dynamics.json              ║"
echo "╠══════════════════════════════════════════════════════════════════════╣"
echo "║  CONDITION MATRIX  (5 shapes × 4 colours × 3 eps = 60 total)        ║"
echo "║  Shapes  : horiz · vert · tri · inv-tri · full                       ║"
echo "║  Colours : green · black · red · blue                                ║"
echo "╠══════════════════════════════════════════════════════════════════════╣"
echo "║  PRE-RECORD CHECKLIST                                                ║"
echo "║  [ ] Whiteboard taped flat; marks away from tape edges               ║"
echo "║  [ ] Eraser face clean; rotate/wipe face periodically               ║"
echo "║  [ ] Markers uncapped only when drawing; recap immediately           ║"
echo "║  [ ] Lighting constant                                               ║"
echo "║  [ ] No wrist camera mounted                                         ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""
read -rp "  Pre-record checklist confirmed. Press Enter to begin ... "

# ─────────────────────────────────────────────────────────────────────────────
#  AUTO-DETECT: resume from last recorded session
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR="${HOME}/datasets/hpi_experiment/wiping/data/chunk-000"
START_SESSION=1

if [[ -d "$DATA_DIR" ]]; then
    FILE_COUNT=$(ls "${DATA_DIR}"/*.parquet 2>/dev/null | wc -l)
    START_SESSION=$(( FILE_COUNT + 1 ))
    echo ""
    echo "  ↺  Existing dataset: ${FILE_COUNT} session file(s) found"
    echo "     Sessions 1–${FILE_COUNT} will be skipped — resuming at session ${START_SESSION}/20"
else
    echo ""
    echo "  ○  No existing dataset — starting fresh at session 1 (CREATE)"
fi

# ─────────────────────────────────────────────────────────────────────────────
#  RECORDING SESSIONS
#  run_session  <num>  <shape>    <colour>  <ep_start>  <n_eps>
# ─────────────────────────────────────────────────────────────────────────────

echo ""; echo "━━━  SHAPE: HORIZONTAL LINE  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
run_session   1  horiz    green    1  3
run_session   2  horiz    black    4  3
run_session   3  horiz    red      7  3
run_session   4  horiz    blue    10  3

echo ""; echo "━━━  SHAPE: VERTICAL LINE  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
run_session   5  vert     green   13  3
run_session   6  vert     black   16  3
run_session   7  vert     red     19  3
run_session   8  vert     blue    22  3

echo ""; echo "━━━  SHAPE: TRIANGLE  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
run_session   9  tri      green   25  3
run_session  10  tri      black   28  3
run_session  11  tri      red     31  3
run_session  12  tri      blue    34  3

echo ""; echo "━━━  SHAPE: INVERTED TRIANGLE  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
run_session  13  inv-tri  green   37  3
run_session  14  inv-tri  black   40  3
run_session  15  inv-tri  red     43  3
run_session  16  inv-tri  blue    46  3

echo ""; echo "━━━  SHAPE: FULL COVERAGE FILL  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
run_session  17  full     green   49  3
run_session  18  full     black   52  3
run_session  19  full     red     55  3
run_session  20  full     blue    58  3

# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║  ALL 60 EPISODES RECORDED                                           ║"
echo "║  Dataset : ~/datasets/hpi_experiment/wiping/                        ║"
echo "║  Hub ID  : ecappiell/hpi_wiping  (not yet pushed)                   ║"
echo "╠══════════════════════════════════════════════════════════════════════╣"
echo "║  NEXT STEPS                                                          ║"
echo "║  1. Screen episodes with coverage check (wiping_data_collection §5) ║"
echo "║  2. Build variant datasets offline @ vel=8 Hz / accel=8 Hz / cur=5  ║"
echo "║  3. Push: conda run -n lerobot python -c '...push_to_hub()'         ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
