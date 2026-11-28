# Proposal：用夾爪座標估計力判斷接觸，並接進 GR00T（SO-101 新手臂 `my_arm_002`）

> **狀態**：草稿 v0.4（2026-11-27）。v0.2 縮小範圍；v0.3 加回主實驗（只做擦拭、只用看過的角度）；v0.4 記錄上機前已完成的程式（N1、N4、N11、N12、N14、N14a），並修正 `press_axis_sign` 的預設值。
> **工作紀錄**：`WORKLOG_2026-11-27.md`；所有程式改動存在 `n1_n4_n14_changes.patch`（repo 不是 git）。
> **Repo**：`/Users/coconut/Lerobot`（LeRobot 0.5.2 改版，`motor_load_estimation` 基礎分支）
> **相關文件**：`EXPERIMENT_JOURNAL.md`（E001–E028）、`EXPERIMENT_JOURNAL_ARCH.md`（E029–E030）、`wiping_data_collection.md`、`new_arm_defaults.patch`
>
> **標記**：【現有】可以直接用 ·【小改】現有程式要改一點 ·【新寫】還沒有，要寫 ·【已完成】上機前已寫好並通過單元測試（尚未上實機）。
> 編號沿用 v0.1 的 N 編號，方便對照。

---

## 0. 摘要

SO-101 沒有力感測器。本計畫回答三個問題：

1. **Q1 接觸判斷**：把現有 EKF 估計的外力轉到**夾爪座標**之後，能不能分辨「真的接觸」和「空中移動」？白板傾斜 0°、30°、50° 時是否一樣有效？
2. **Q2 接進 GR00T**：把夾爪座標的力**直接接在 state 後面**（V4），用 GR00T N1.5（LeRobot 內建）和 GR00T N1.7（Isaac-GR00T 官方 repo）訓練。
3. **Q3 主實驗**：斜板擦拭時，加力的 V4 是否比純視覺的 V0 好？兩個 GR00T 版本是否結論一致？

沒有量測儀器（電子秤、傾角儀）。Q1 用 **Rerun 即時觀察**，並讓夾爪拿白板筆碰板子，用**畫出的線**當「有沒有碰到」的獨立依據。

---

## 1. 範圍

**要做**
- 新手臂校正（不含已知重量驗證）。
- 夾爪座標的力與 `press_force`（N1），在 Rerun 即時顯示。
- 0°、30°、50° 三個角度的接觸觀察（N4）。
- 斜板擦拭示範資料、V0／V4 資料集（N11、N12、N14、N14a）。
- GR00T N1.5 與 N1.7 各訓練 V0、V4，共 4 個模型（N16）。
- 主實驗評估：4 個模型 × 3 個角度 × 5 次 = 60 次試驗（N13、N15）。

**不做**
- 已知重量重播、Cal A+B、重量驗證（v0.1 的 1.5–1.7、1.9，N2）。
- 電子秤斜板驗證（N3）、guarded approach（N5）。
- 守門員、狀態機、三點量平面、腳本專家（N6–N10）。
- 寫字任務。
- 沒見過的角度的測試：訓練和評估都只用 0°、30°、50°。
- V2（世界座標力）：不訓練、不評估。

---

## 2. 座標約定

已用官方 URDF 在 Pinocchio 驗證（commit `141aea7`）：
- `gripper_frame_link` 的 **+z 軸是從手腕指向夾爪尖端的方向**。
- 工具沿此方向壓板子時，接觸力主要落在夾爪座標的 z 分量。定義 `press_force = press_axis_sign × F_z^local`，**sign 預設 +1**，Phase 2 實測確認。
  - 依據：估計器的 `tau_ext = tau_motor − tau_model`（`lpf_state_estimator.py`），重量驗證腳本用 `m = fz / g`，所以 wrench 是「手臂對外施加的力」。工具沿 +z 壓板子時，夾爪座標的 fz 為正。單元測試也確認了這一點。
  - v0.1–v0.3 寫的 −1 是錯的。
- 現有的 `tcp/wrench/*` 是世界座標軸（`LOCAL_WORLD_ALIGNED`），保留不動。
- 6 維 wrench 只用 5 個關節反推，是不完全可解的問題（DLS 近似解），所以判斷以夾爪 z 方向為主。

**為什麼用夾爪座標**：板子傾斜時，同樣的壓力在世界座標會分散到 x 和 z，比例隨角度變；在夾爪座標則一直落在 z。預期的好處是「力特徵在不同角度間比較一致」，模型是否因此表現更好由 Q3 回答。

---

## 3. 流程

以下指令都在 `conda activate lerobot` 之後、在 repo 根目錄執行：

```bash
export HF_USER=<你的 HF 帳號>
export DATA_ROOT=/home/<user>/datasets/new_arm   # 一定要用絕對路徑：引號裡的 ~ 不會展開（E022 踩過）
export ROBOT_ID=my_arm_002
export FOLLOWER_PORT=/dev/ttyACM0
export LEADER_PORT=/dev/ttyACM1
# 相機路徑是舊電腦的設定（E022）；換電腦要用 lerobot-find-cameras opencv 重新確認
export CAMS='{"top": {"type": "opencv", "index_or_path": "/dev/video2", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}, "corner": {"type": "opencv", "index_or_path": "/dev/video0", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}}'
```

每個 Phase 最後都有一個**通過條件（Gate）**，沒過就不要進下一個 Phase。

### Phase 0 — 環境與硬體

**硬體**
- 新手臂（12 V 版 STS3215）和主臂。
- 相機 top 和 corner，位置固定。白板斜到 50° 時要確認 corner 不會被板子擋住。
- 白板，加一個能固定在 0°、30°、50° 的支架或墊塊。角度用手機水平儀 app 量，每次擺放都用同一組墊塊，確保可重現。
- 白板四角貼 ArUco 標記（列印即可），評估時用來把斜板影像拉正（N13）。
- 板擦、白板筆（Q1 用）。

**軟體**
```bash
conda env create -f environment.yml && conda activate lerobot
python -c "import pinocchio, casadi, lerobot; print('OK')"
python -c "import pinocchio as pin; m = pin.buildModelFromUrdf('src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf'); print(m.nq)"   # 應該印出 6
lerobot-find-port
```
- **Thor（aarch64）**：環境檔只在 macOS arm64 和 Ubuntu x86_64 上產生過。pinocchio、casadi、PyTorch（JetPack 7）要先在 Thor 上確認裝得起來。
- **GR00T N1.5 在 Thor**：`pyproject.toml` 的 `groot` extra 裡，`decord` 只在 x86_64 安裝，`flash-attn` 在 aarch64 要自行編譯。要在 Thor 上部署 N1.5，這裡要先試。
- `.gitignore` 排除了 `*.urdf` 和 `*.stl`，用 git 搬到 Thor 時要另外複製 `src/lerobot/robots/so_follower/SOARM101/SO101/`。

**Gate G0**：import 全部 OK、URDF 的 nq = 6、相機穩定 30 fps、三個角度下兩台相機都看得到板面和接觸點。

### Phase 1 — 新手臂校正【現有】

**1.1 設定馬達、校正手臂**
```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=$FOLLOWER_PORT
lerobot-setup-motors --teleop.type=so101_leader --teleop.port=$LEADER_PORT
lerobot-calibrate --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$ROBOT_ID
lerobot-calibrate --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader
```

**1.2 摩擦校正掃描**（先暖機 5 分鐘）
```bash
lerobot-calibrate-so-dynamics --robot.type=so101_follower --robot.port=$FOLLOWER_PORT \
  --robot.id=$ROBOT_ID --visualize=true
# 輸出：~/.cache/huggingface/lerobot/calibration/robots/so_follower/${ROBOT_ID}_dynamics.json
```

**1.3 空中資料**：錄 3 條、每條約 60 秒，完全不碰東西，速度有快有慢，涵蓋白板附近的工作區。
```bash
lerobot-record --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$ROBOT_ID \
  --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader \
  --enable_torque_estimator=true --estimation_method=ekf \
  --dataset.repo_id=$HF_USER/freespace_$ROBOT_ID --dataset.root=$DATA_ROOT/freespace_$ROBOT_ID \
  --dataset.fps=30 --dataset.episode_time_s=60 --dataset.reset_time_s=10 --dataset.num_episodes=3 \
  --dataset.single_task="Free-space motion, no contact" --dataset.push_to_hub=false
```

**1.4 空載歸零（tare）**：用 1.3 的空中資料（腳本說明裡寫明可以用 free-space 錄影代替 0 g 那條）。摩擦校正每改一次就要重做。
```bash
PYTHONPATH=$(pwd)/src python scripts/hpi_tare_zero_load.py --robot_id $ROBOT_ID \
  --dataset_repo_id $HF_USER/freespace_$ROBOT_ID --dataset_root $DATA_ROOT/freespace_$ROBOT_ID \
  --episodes 0 1 2 --window 0 1e9 --apply
```
- `--window 0 1e9` 表示用整條 episode（預設的 11–55 s 是舊母帶的時間窗）。
- 結果存成 `${ROBOT_ID}_tau_ext_tare.json`，估計器會自動載入。

**1.5 現場檢查**：用手推手臂末端，在 Rerun 看 τ_ext 有沒有反應。
```bash
lerobot-teleoperate --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$ROBOT_ID \
  --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader \
  --enable_torque_estimator=true --estimation_method=ekf --display_data=true --fps=30
```

**跳過 Cal A+B 的影響**：`hpi_fit_calibration_ab.py` 需要已知重量資料（`--loaded_*`、`--episode_mass_g` 必填），所以不跑。負載相關的摩擦係數 κ 會維持掃描的結果，估計精度可能不如舊手臂（約 5 g）。對接觸判斷的影響在 Phase 3 觀察。

**工具重量**：夾爪夾著板擦或筆時，工具重量會讓估計出現跟姿勢有關的偏差（v0.1 的 N19）。這一版先不補模型，靠 N4 在每次接近前於空中歸零（`rezero`）。如果 Phase 3 發現偏差隨姿勢變化太大、歸零壓不住，再回頭做 N19。

**Gate G1**：空中亂動時 τ_ext 接近 0；用手推，訊號有明顯反應。

### Phase 2 — 夾爪座標的力【新寫 N1】

1. N1【已完成】（見 §4）。
2. 確認正負號：開 `lerobot-teleoperate --display_data=true`，在平放的白板上輕壓，看 Rerun「Contact」分頁的 press force 是否變正；不是就加 `--press_axis_sign=-1`（`lerobot-record`、`lerobot-teleoperate`、`record_tilted_board.sh` 的 `PRESS_AXIS_SIGN` 都要一致）。

**Gate G2**：Rerun 裡看得到 `tcp/wrench_local/*` 和 `tcp/press_force`；平放輕壓時 `press_force` 為正。

### Phase 3 — 斜板接觸觀察（Q1）

**設定**：夾爪夾白板筆，板子依序擺 0°、30°、50°。

**每個角度做的事**（遙控，Rerun 開著，同時用 `lerobot-record` 錄下來）：
1. 空中亂動約 10 秒，不碰板子。
2. 慢慢靠近、筆尖碰到板子、停住幾秒、離開，重複幾次。
3. 碰到後沿板面畫一段直線。
4. 刻意大力和輕力各碰一次。

**接觸的獨立依據**：筆畫出來的線。有線的時段就是有接觸；線斷掉的地方就是離開了板面。把相機畫面裡線出現和斷開的時間點，跟 `press_force` 對照。

**在 Rerun 看的重點**：
- 空中移動時，`press_force` 是否保持在 0 附近？快速揮動時有沒有假的尖峰？
- 筆尖碰到的瞬間是否有明顯跳起？離開後是否回到 0？
- 畫線時，線斷掉的地方，`press_force` 是否也掉下來？
- 三個角度下，接觸時的 `press_force` 大小和形狀是否相近？跟世界座標的 `tcp/wrench/fz` 對照，看夾爪座標是否真的比較不受角度影響。
- 筆尖的接觸力比板擦小，是比較嚴格的測試。筆看不清楚時，再換板擦看一次。

錄資料指令（每個角度一個 task 字串，角度寫成 tag）：
```bash
lerobot-record --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$ROBOT_ID \
  --robot.cameras="$CAMS" \
  --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader \
  --enable_torque_estimator=true --estimation_method=ekf --display_data=true \
  --dataset.repo_id=$HF_USER/contact_probe_$ROBOT_ID --dataset.root=$DATA_ROOT/contact_probe_$ROBOT_ID \
  --dataset.fps=30 --dataset.episode_time_s=60 --dataset.reset_time_s=15 --dataset.num_episodes=3 \
  --dataset.single_task="Touch the whiteboard with a pen ang:0" --dataset.push_to_hub=false
# 換角度時加 --resume=true，並把 tag 改成 ang:30、ang:50
```

**接觸判斷【已完成 N4】**：
1. 用 Phase 1.3 的空中資料統計雜訊，挑出進入門檻：
   ```bash
   PYTHONPATH=$(pwd)/src python scripts/hpi_press_force_noise.py \
     --dataset_repo_id $HF_USER/freespace_$ROBOT_ID --dataset_root $DATA_ROOT/freespace_$ROBOT_ID
   ```
   腳本會列出每個候選門檻在空中資料裡的誤觸次數（`events` 欄），挑一個是 0 的。1.3 是在 tare 之前錄的，偏移會比較大，但判斷器啟動時會自己歸零。
2. 即時判斷：在 `lerobot-teleoperate`／`lerobot-record` 加 `--contact_on_threshold_n=<值>`（離開門檻預設是一半，可用 `--contact_off_threshold_n` 改）。**啟動時手臂要停在空中不動**，前 0.3 秒會拿來歸零。
3. 在 Rerun「Contact」分頁對照畫出的線：
   - 上：press force（灰 = 原始、藍 = 歸零後）與進入／離開門檻線。
   - 中：接觸狀態（1 = CONTACT、0 = FREE）。
   - 下：夾爪座標與世界座標的 fx／fy／fz 並排。
   - 都只顯示最近 15 秒。
4. 門檻定下來之後寫進紀錄，之後的錄資料和評估都固定不改。

**Gate G3（質性）**：三個角度在 Rerun 上，接觸和空中移動都能用 `press_force` 明顯分開；N4 的狀態跟畫線的時段一致，空中沒有明顯誤觸。
- 通過 → 進 Phase 4。
- 不通過 → 記錄是哪一種情況失敗（快速移動誤觸？某個角度訊號太小？），再決定要補 N19、調濾波，或停在這裡。

### Phase 4 — 錄擦拭示範資料

**任務**：擦掉斜板上的白板筆墨跡。

**步驟**
1. 【已完成 N11】`record_tilted_board.sh`：條件迴圈是「角度（0／30／50）× 墨跡顏色（4 色）」，共 12 個 session。
   ```bash
   EPS_PER_CONDITION=<每格條數> CONTACT_ON_N=<門檻> ./record_tilted_board.sh
   ```
   - 需要的環境變數：`HF_USER`、`DATA_ROOT`、`ROBOT_ID`、`FOLLOWER_PORT`、`LEADER_PORT`、`CAMS`、`EPS_PER_CONDITION`。
   - 資料集：`$HF_USER/tilted_wipe_$ROBOT_ID`，放在 `$DATA_ROOT/tilted_wipe_$ROBOT_ID`。
   - 估計器 `ekf`；task 字串例如 `Wipe the marks off the whiteboard ang:30 col:blue`。
   - 進度記在 `$DATA_ROOT/tilted_wipe_${ROBOT_ID}.sessions_done`，重跑時會跳過已完成的 session。
2. 【已完成 N12，併進 builder】拿掉 `ang:`／`col:` tag 的工作在 5.1 建 V0／V4 時一起做（`--strip_task_tags ang col`），條件另存成 `conditions.csv`。沒有另寫腳本，影片少重新編碼一次。
3. 【新寫 N13】覆蓋率工具：錄資料時用來篩掉沒擦乾淨的示範。

**每條示範都要檢查**：
- `press_force` 曲線應該是「接近 0 → 碰到時跳起 → 擦的時候維持 → 離開後回到 0」。
- 覆蓋率沒達到門檻的丟掉。
- 照 `wiping_data_collection.md` §3：板擦面要定期清、筆用完要蓋好、燈光保持固定。

**Gate G4**：每個角度的示範條數都達標（數量待決定，見 §6），而且都通過檢查。

### Phase 5 — 訓練（Q2）

**5.1 資料集變體**
- V0 = 6 維關節位置。
- V4 = 6 維位置 + 夾爪的 τ_ext、開合角度、開合速度 + 6 維**夾爪座標** wrench，共 15 維【已完成 N14】。
- 部署端濾波設定預設跟 builder 一致（8／8／5 Hz）【已完成 N14a】。
```bash
PYTHONPATH=$(pwd)/src python scripts/hpi_build_wiping_variants.py --robot_id $ROBOT_ID \
  --src_repo_id $HF_USER/tilted_wipe_$ROBOT_ID --src_root $DATA_ROOT/tilted_wipe_$ROBOT_ID \
  --variants_root $DATA_ROOT/variants/tilted_wipe --variants V0 V4 --strip_task_tags ang col
# 輸出：$DATA_ROOT/variants/tilted_wipe/V0、.../V4（repo_id：$HF_USER/tilted_wipe_${ROBOT_ID}_V0／_V4）
#       以及 $DATA_ROOT/variants/tilted_wipe/conditions.csv
```
- 力特徵直接接在 `observation.state` 後面（E025–E028：flat concat 比 TA-VLA 式 token 好）。GR00T N1.5 的 `max_state_dim = 64`，15 維放得下。

**5.2 GR00T N1.5**【現有】：LeRobot 內建，`base_model_path = "nvidia/GR00T-N1.5-3B"`。V0 和 V4 各訓練一次。
```bash
lerobot-train --policy.type=groot --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=$HF_USER/tilted_wipe_${ROBOT_ID}_V4 --dataset.root=$DATA_ROOT/variants/tilted_wipe/V4 \
  --output_dir=outputs/train/groot15_tilted_wipe_V4
# V0 換成 _V0 和 .../tilted_wipe/V0。其餘參數（batch size、steps 等）以 lerobot-train --help 和 policies/groot/README.md 為準
```
`--output_dir` 不能事先存在。V0 和 V4 的訓練參數和 seed 要相同，只換資料集。

**5.3 GR00T N1.7**【新寫 N16】：走 Isaac-GR00T 官方 repo，V0 和 V4 各訓練一次，見 §4 N16。

**5.4 Brev**：L40S 48GB；資料集推私有 HF Hub 或 rsync；`brev shell` + tmux 訓練；訓練完把 checkpoint 拉回 Thor，再把機器停掉。

**Gate G5**：4 個模型的驗證集 loss 都收斂；同一段資料，離線 builder 和部署端 processor 算出的 V4 state 一致（N14a）。

### Phase 6 — 主實驗（Q3）

**實驗條件**

| 代號 | 模型 | state |
|---|---|---|
| A0 | GR00T N1.5 | V0（純視覺加位置） |
| A4 | GR00T N1.5 | V4（加夾爪座標力） |
| B0 | GR00T N1.7 | V0 |
| B4 | GR00T N1.7 | V4 |

**角度與次數**：0°、30°、50°，每個條件每個角度 5 次，共 4 × 3 × 5 = **60 次試驗**。

**部署**（N1.5）：
```bash
lerobot-rollout --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=$ROBOT_ID \
  --robot.cameras="$CAMS" --policy.path=outputs/train/groot15_tilted_wipe_V4/checkpoints/last/pretrained_model \
  --task="Wipe the marks off the whiteboard" --duration=60 \
  --variant=V4 --enable_torque_estimator=true --estimation_method=ekf
# V0 用 --variant=V0；其餘參數以 lerobot-rollout --help 為準
```
- `lerobot-rollout` 的 `estimation_method` 預設是 `lpf`，一定要明確指定 `ekf`，跟錄資料時一樣。
- N1.7 的部署方式見 N16。

**指標**（門檻在評估前固定，不能事後調）：

| 指標 | 定義 |
|---|---|
| 覆蓋率 | (初始墨跡像素 − 剩餘墨跡像素) ÷ 初始墨跡像素，斜板影像先用 ArUco 拉正（N13） |
| 任務成功 | 覆蓋率 ≥ 80% |
| 懸空比例 | 擦拭動作期間，N4 判斷為 FREE 的時間比例 |
| 峰值力／過載 | `press_force` 最大值；夾爪馬達（id=6）過載次數 |
| 完成時間 | 從開始到退回待命姿勢 |

所有條件（包含 V0）都記錄 `press_force`，所以 V0 也能算懸空比例和峰值力。

**規則**（沿用 `wiping_data_collection.md` §6–7 的教訓）
- 所有條件用同一組固定的墨跡版型，每次重新畫，但分布相同。
- 60 次試驗的順序隨機排，避免馬達發熱造成偏差（E028）。發熱嚴重時中間休息，並記錄下來。
- 相機位置和燈光固定。
- 每次試驗都存完整的 `press_force` 曲線和 action stream。

**評估工具**【新寫 N15】：`scripts/eval_tilted_board.py`

**Gate G6**：完成結果表（指標 × 條件 × 角度），並對照 Q1–Q3 寫結論。每格只有 5 次，結論要寫明樣本數。

---

## 4. 新寫／小改項目

依賴關係：N1 → N4 → N11／N12／N13 → N14／N14a → N16 → N15。

### N1 夾爪座標力【已完成】
- **檔案**：`src/lerobot/robots/so_follower/dynamics/tcp_wrench_processor.py`（即時）、`dynamics/offline_recompute.py`（離線重算）。
- **內容**：
  - 新增 `tcp/wrench_local/{fx,fy,fz,tx,ty,tz}`：`R = data.oMf[tcp_frame_id].rotation`，`f_local = Rᵀ f_world`，`τ_local = Rᵀ τ_world`。
  - 新增 `tcp/press_force = press_axis_sign × f_local_z`。
  - 設定欄位：`publish_local_wrench: bool = True`、`press_axis_sign: float = 1.0`（依據見 §2）；CLI `--press_axis_sign`。
  - 新錄的資料集 `observation.state` 會多 7 個值（6 維夾爪座標 wrench + press_force）；V0／V2 builder 是按名稱取值，不受影響。
  - 原本的世界座標欄位不動，舊的 V2 特徵不受影響。
- **驗收**：
  - 單元測試（`tests/robots/so_follower/dynamics/test_tcp_wrench_processor.py`，已通過）：轉換來回數值不變；夾爪朝正下方時 local z ≈ −world z；沿工具 +z 推時 press_force > 0；離線和即時結果一致。
  - Rerun 顯示得到新欄位（「Contact」分頁）。
  - 離線路徑跟原本的 `recompute_tcp_wrench` 一樣不扣 wrench tare；即時路徑會扣。

### N4 接觸判斷【已完成】
- **檔案**：`src/lerobot/robots/so_follower/dynamics/contact_detector.py`。
- **介面**：
  - `ContactDetector(on_threshold_n, off_threshold_n, on_frames=3, off_frames=5, rezero_window_s=0.3)`
  - `update(press_force, t) -> ContactState`（FREE／CONTACT）
  - `rezero()`：在空中扣掉整體偏移。
- 即時版本 `ContactDetectorProcessorStep` 接在 `TCPWrenchProcessorStep` 後面，用 `--contact_on_threshold_n` 開啟（不給就不啟用，行為跟原本一樣）。
  - 存進資料集：`contact/state`、`contact/press_force_zeroed`。
  - 只顯示在 Rerun、不存：門檻線和偏移量。
  - 只在啟動時歸零一次（前 0.3 秒）。`lerobot-record` 不會在每條 episode 之間重設 observation pipeline，所以中途不會再歸零。
- 門檻值不預設，由 `scripts/hpi_press_force_noise.py` 和 Phase 3 的觀察決定，之後固定不改。
- **驗收**：單元測試已通過（`test_contact_detector.py`）；上機後，Rerun 上的狀態要跟畫線的時段一致，空中段沒有誤觸。

### N11 斜板錄資料腳本【已完成】
- **檔案**：`record_tilted_board.sh`（參考 `record_wiping.sh` 的 session／resume 架構）。
- **內容**：條件迴圈「角度（0／30／50）× 墨跡顏色」；`--dataset.root` 用絕對路徑；`--dataset.single_task` 用英文指令加 tag（如 `ang:30 col:blue`）。`--dataset.tags` 只記整個資料集的標籤，不能用來分辨每一條的條件。

### N12 拿掉條件 tag【已完成，併進 builder】
- **檔案**：`scripts/hpi_build_wiping_variants.py` 的 `--strip_task_tags`（以及 `split_task_tags()`）。不另寫腳本；「依接觸時間切指令」不做。
- **內容**：建 V0／V4 時，把指定的 tag 從 task 拿掉，條件寫到 `<variants_root>/conditions.csv`（episode_index、原始 task、清理後 task、各 tag 的值）。原資料集不動。不加這個參數時，行為跟原本一樣。
- **驗收**：新資料集的 task 字串裡沒有 tag；`conditions.csv` 的條數跟 episode 數一致（要用實際資料確認）。

### N13 覆蓋率【新寫】
- **檔案**：`scripts/eval_metrics/wipe_coverage.py`。
- **背景**：E025 用的 rollout 評估腳本（`hpi_wiping_rollout_eval.py`）在另一個 worktree（`hpi_act`），不在這個 repo；`wiping_data_collection.md` §5 只有算法描述，沒有程式碼。可以把那個 worktree 的覆蓋率程式搬過來，或照 §5 重寫。
- **內容**：
  - 用板角的 ArUco 標記做 homography，把斜板影像拉正。
  - 擦拭前後各拍一張，墨跡像素門檻 → 覆蓋率。
  - 只算板面範圍，處理手臂陰影（`wiping_data_collection.md` §5）。
- **驗收**：每個角度各挑幾張影像，跟目視比對，覆蓋率要合理（沒有儀器，以目視為準）。

### N14 V4 變體／N14a 部署端濾波一致【已完成】
- **N14**：
  - 檔案：`scripts/hpi_build_wiping_variants.py` 加 V4，`dynamics/variant_obs_processor.py` 加部署端 V4。
  - 內容：V4 = [6 維位置、夾爪 τ_ext／開合角度／開合速度、6 維夾爪座標 wrench]，共 15 維。跟現有 V2 只差最後 6 維的座標系。
  - τ_ext 用 E024 的 L2 定義（τ_motor − G − C − B，不含 M·d²q）。builder 和部署端共用 `variant_tau_ext()`、`assemble_v4_state()`（`offline_recompute.py`）。
  - 輸出 repo_id 改成 `--dst_repo_id_prefix`（預設是 `--src_repo_id`，所以舊用法的輸出名稱不變）。
- **N14a**：
  - `variant_obs_processor.py` 寫死的截止頻率是速度 8、電流 5、加速度 5 Hz；`hpi_build_wiping_variants.py` 的加速度是 8 Hz。
  - 改成可以從 rollout 參數設定（`--variant_velocity_cutoff_hz`、`--variant_acceleration_cutoff_hz`、`--variant_current_cutoff_hz`），預設 8／8／5 Hz。用 5 Hz 資料訓練的舊模型要加 `--variant_acceleration_cutoff_hz=5`。
- **驗收**：`test_variant_v4.py`（已通過）：合成資料上，離線 builder 和部署端 step 算出的 V4 一致（誤差 < 1e-5）。上機後要用實際資料再確認一次（Gate G5）。
- **另外發現的問題（沒有改，見 E031）**：部署端 V1–V3 的 τ_ext 有扣慣性項 M·d²q，builder 沒有，所以舊的 V2 模型部署時的輸入跟訓練時不一樣。V4 沒有這個問題。

### N15 評估流程【新寫】
- **檔案**：`scripts/eval_tilted_board.py`。
- **內容**：
  1. 產生實驗表（4 條件 × 3 角度 × 5 次），固定 seed 打亂順序並存檔。
  2. 每次試驗前提示操作的人換角度、畫墨跡、拍擦拭前的照片。
  3. 執行一次 rollout（N1.5 走 `lerobot-rollout`；N1.7 走 N16 的部署程式）。
  4. 拍擦拭後的照片，呼叫 N13 算覆蓋率；用 N4 算懸空比例。
  5. 每次試驗存一份指標 CSV 和力曲線，每次評估寫到自己的輸出資料夾。
- **驗收**：用一個條件跑一輪完整流程，所有欄位都有值。

### N16 GR00T N1.7【新寫】
- 在 Brev（L40S 48GB 以上）用 Isaac-GR00T 官方 repo 微調，V0 和 V4 各一次。
- 資料集格式轉換：LeRobot 0.5.2 → Isaac-GR00T 需要的格式，包含 `meta/modality.json`（細節待確認）。
- 設定 new embodiment，state 放 V0 或 V4。
- **部署的難點**：Isaac-GR00T 的推論不經過 LeRobot 的 rollout，EKF 估計器、V4 特徵、`press_force` 記錄都要自己橋接到它的推論程式。橋接方式待確認。
- Thor 端用官方 TensorRT pipeline（JetPack 7.2，`build_trt_pipeline.py`）。
- **不要做**：不要把整個 LeRobot 升到新版。官方新版的馬達驅動換成了 rustypot，估計器是改在 0.5.2 上的。

### 選做
- **N17**：`so_follower.py` 多讀 `Present_Temperature`（E028 發現發熱造成同批次越後越差）。60 次試驗要跑很久，建議做。
- **N18**：補 `scripts/hpi_test_variant_obs_processor.py`（`variant_obs_processor.py` 的文件提到，但檔案不存在）。
- **N19**：工具負載與筆尖 frame，Phase 3 發現工具重量造成的偏差壓不住時才做（細節見 v0.1）。

---

## 5. 風險

1. **Thor 環境**：aarch64 上的 pinocchio、casadi、PyTorch，以及 GR00T N1.5 的 `decord`、`flash-attn`。
2. **沒有 Cal A+B**：κ 沒有用已知重量資料微調，估計精度可能比舊手臂差。
3. **Q1 只靠目視和畫線**：結論是質性的。錄下的資料保留，之後需要數字時可以離線回放、補標註。
4. **估計方法要指定**：`lerobot-record` 預設 `ekf`、`lerobot-rollout` 預設 `lpf`。
5. **濾波設定與 τ_ext 定義**：部署端濾波已改成可設定（N14a）；V1–V3 部署端多扣慣性項的問題記在 E031，沒有改。
6. **5 軸可達範圍**：50° 時工具不一定能垂直板面，接觸力會有一部分不在夾爪 z 方向。Phase 3 要留意。
7. **夾爪馬達過載和發熱**：E025 中 V2 有 12/36 次夾爪馬達（id=6）過載。不要長時間大力頂住板子；試驗順序隨機；考慮做 N17。
8. **夾持板擦的品質**：E025 最大的失敗原因是板擦夾得不好（差約 1 cm），跟力無關，會蓋掉 V0／V4 的差異。見 §6。
9. **N1.7 部署橋接**：見 N16。
10. **樣本數小**：每格 5 次，差異小的話分不出來。
11. **Mac 上的 OpenMP 衝突**：在 Mac 的 conda 環境 `lerobot` 裡，`lerobot-record`、`lerobot-rollout` 啟動時會出現 OMP Error #15（libomp 被重複載入）。實機那台電腦要先確認能不能正常執行。

---

## 6. 待決定

- **板擦怎麼拿**：每條示範都從桌上夾起板擦（E025 的做法），還是一開始就固定在夾爪上？固定在夾爪上可以排除夾持品質的干擾（風險 8），讓比較集中在力的效果。
- **示範數量**：每個角度錄幾條。參考：E017 的擦拭資料集是 60 條（平放板子）。
- **N1.7 的資料格式與部署橋接細節。**

---

## 7. 已經完成的事（2026-11-27）

- **上機前的程式**（細節見 `WORKLOG_2026-11-27.md`）：N1、N4（含 CLI 參數與 Rerun「Contact」分頁）、空中雜訊統計腳本、N11、N12（併進 builder）、N14、N14a。相關測試共 75 個，全部通過，尚未上實機。
- **E031**：記錄 V1–V3 部署端 τ_ext 多扣慣性項的問題，以及截止頻率預設值的改變。
- **Mac 開發環境**：建好 conda 環境 `lerobot`（pinocchio 3.9.0、rerun 0.26.2、pytest）。

- **補上 SO-101 URDF**：來源 TheRobotStudio/SO-ARM100 的 `Simulation/SO101/`，commit `141aea7`，放在 `src/lerobot/robots/so_follower/SOARM101/SO101/`。用 Pinocchio 驗證過關節名稱、`gripper_frame_link` 及其 +z 方向。
- **換掉舊手臂的預設值**：15 個檔案裡的 `my_arm_001` 換成 `my_arm_002`；6 支校正／驗證腳本的舊資料集預設值改成必填。改動存在 `new_arm_defaults.patch`（還原：`patch -R -p1 < new_arm_defaults.patch`）。
- **馬達電壓**：確認是 12 V 版，`motor_parameters.py` 不用改。

---

## 8. 參考

**內部文件**
- `EXPERIMENT_JOURNAL.md`：E001（摩擦校正）、E017（擦拭資料集 V0–V3）、E025（ACT 擦拭評估，V0／V2 都是 21/36）、E025–E028（flat concat 比 TA-VLA 式 token 好）、E028（發熱）。
- `EXPERIMENT_JOURNAL_ARCH.md`：E029、E030（EKF 擾動觀測器）。
- `wiping_data_collection.md`：覆蓋率算法（§5）、評估指標與規則（§6–7）。
- `src/lerobot/robots/so_follower/dynamics/README.md`：估計器架構與指令。
- `src/lerobot/policies/groot/README.md`：LeRobot 內建 GR00T N1.5。

**外部文獻**
- TA-VLA（CoRL 2025）：arXiv 2509.07962
- Compliance for Free（45° 白板、SmolVLA）：arXiv 2609.19976
- GR00T N1.7 on Jetson Thor：jetson-ai-lab.com/tutorials/groot_n17_on_thor/
- SO-101 URDF：github.com/TheRobotStudio/SO-ARM100（`Simulation/SO101/`）
