# 實機資料收集：疊放盒子的重量分類（orange_robot，Thor）

建立日期：2026-12-07，2026-12-08 改成「一顆盒子一條整段 episode」　｜　branch `groot-n1.7-force`　｜　對應文件：`THOR_TODO.md` §4、§6–§8、`sim/BREV.md`（模擬資料）

這份說明實機要怎麼錄 GR00T 的示範資料、錄完怎麼上傳到 Hugging Face，讓實機資料和 `sim/` 產生的模擬資料是同一個任務、同樣的擺設。
環境安裝、遙控、秤重校正照 `THOR_TODO.md` §1–§7，這裡不重複。標 **【未驗證】** 的步驟還沒在 Thor 上跑過。

## 0. 開始前要先決定的事

這幾項跟 `THOR_TODO.md` §8（2026-12-01 的設計）或模擬不一樣，錄之前要決定，決定了寫進 journal：

| 項目 | 模擬目前的做法 | `THOR_TODO.md` §8 | 本文件的建議 |
| --- | --- | --- | --- |
| 任務形式 | 4 顆盒子疊在一起，一次拿最上面的，放到左右兩區、每區最多疊 2 顆 | 桌上一次只放一個物品，放進箱子 | 照模擬（實機擺設配合模擬，2026-12-07 決定） |
| 輕重放哪邊 | 重（50 g）放右、輕（30 g）放左 | 輕重隨機分到左右，只靠指令決定 | 照模擬：重放右、輕放左（`--weight_sort.heavy_bin=right`）。盒子裡的豆子看得到，量不同的話模型可能從外觀學到捷徑，要注意 |
| 每顆的夾取起點 | 第 1 顆從休息姿勢；第 2–4 顆從上一次放完的「準備夾取位置」 | 固定的起始姿勢 | 照模擬：放置結束在下一顆的準備位置（最後一顆回休息姿勢），程式會檢查，見 §3 |
| 秤重姿勢的手腕 | 手腕轉到相機朝上（wrist_roll −90°） | E033 的姿勢（wrist_roll 約 +91°） | 照模擬，姿勢檔已做好：`sim/weigh_pose_camup_orange_robot.json`，見 §2 |
| 資料欄位 | `observation.state` 6 維（6 個關節角度） | 124 維（角度、電流、負載、速度）加 `observation.hpi` 力估計 9 維 | 錄的時候全部存（分類器要用力的資料）；訓練用的資料集由 §6 的腳本轉成 6 個關節角度（B1 再加 2 維），和模擬、部署時一樣 |
| 一條 episode 的內容 | 一顆盒子：夾取 → 程式移到秤重姿勢、秤重 → 放置（2026-12-07 起） | 夾取、放置分開錄 | 照模擬，一顆盒子一條（2026-12-08 決定），見 §3 |

## 1. 場地擺設（照模擬）

座標以手臂底座為準：x 是正前方，「左」是手臂自己的左邊。數字來自 `sim/weight_sort_sim/layout.py`。

| 東西 | 位置和尺寸 |
| --- | --- |
| 盒堆 | 4 顆疊在一個墊高台上；墊高台中心在底座前緣正前方 25 cm |
| 左區、右區 | 各一個墊高台；比盒堆再往前 5.5 cm，往左、往右各 15 cm |
| 墊高台（3 個一樣） | 高 3 cm，上面 6 × 6 cm（大約盒身大小） |
| 盒子 | 盒身直徑 5.8 cm、高 1.9 cm；盒蓋直徑 6.5 cm、高 1.1 cm；兩顆 30 g、兩顆 50 g |
| 相機 | front（燈箱上的外部相機）和 wrist（夾爪相機），640 × 480、30 fps。名稱一定要叫 `front` 和 `wrist`，模擬資料用的是這兩個名字 |

- 盒子尺寸是估的，沒有量過。用游標卡尺量實機盒子，差很多的話告訴我，模擬要跟著改。
- 三個墊高台都在黑色桌墊上，左區的墊高台不能擋到秤重姿勢時夾著的盒子。
- 擺好之後拍一張 front 相機的畫面，和模擬的 front 畫面對照，看位置、角度是否接近。

## 2. 開始前的準備（每次開機）

```bash
micromamba activate lerobot07
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd ~/Lerobot_force && git pull && git log -1 --format='%h %s'   # 記下 commit
hf auth whoami                                                   # 要能上傳（Write token），見 THOR_TODO §4
lerobot-find-cameras opencv                                       # 確認 front、wrist 的 index_or_path
```

**秤重姿勢檔：直接用模擬的值，不用自己擺。** `sim/weigh_pose_camup_orange_robot.json` 就是模擬用的秤重姿勢
（`sim/scripts/generate_demos.py` 的 `WEIGH_POSE_REAL`）：E033 的姿勢（`experiments/e033/weigh_pose_orange_robot.json`），
只把 wrist_roll 從 +90.8° 轉到 −90°（夾爪相機朝上）。關節角度用的是 orange_robot 的校正，所以模擬和實機是同一個姿勢。
夾爪的值不會用到（秤重時維持夾住時的指令；空夾爪秤重時夾到 0）。

- 第一次用之前，空手（不夾東西）讓手臂慢慢移過去看一次：手腕轉到 −90° 時線材不能被拉扯、相機要朝上。
  有問題就停下來告訴我，不要自己改檔案（模擬要跟著改）。
- 機器人換過校正（重新 `lerobot-calibrate`）的話，這個姿勢要重新確認。

## 3. 錄什麼：一顆盒子一條整段 episode

指令文字和模擬**一字不差**：`Sort the object by weight`。一條 episode 是一顆盒子，分成四段（和模擬的 `segments` 一樣）：

| 段落 | 誰控制 | 有沒有錄 | 什麼時候結束 |
| --- | --- | --- | --- |
| 夾取 `pick` | 你用 leader 遙控 | 錄 | 夾爪夾住（電流 > 10），而且夾爪比**開始夾住那一刻**高 8 cm 以上，維持 0.5 秒 → 程式自動接手 |
| 移到秤重姿勢 `to_weigh` | 程式（每秒 20°） | 錄 | 到秤重姿勢 |
| 秤重 `weigh` | 程式（靜止 0.5 秒、上下 2 下，每下 4 秒，最後停 0.5 秒，共 9 秒；每下的高度、速度和 E033 一樣） | 錄 | 做完 |
| 對齊 | follower 停在秤重姿勢；你把 leader 擺到差距都在 3° 以內、leader 夾爪比較閉合，保持 1 秒 | **不錄** | 對齊 |
| 放置 `place` | 你用 leader 遙控 | 錄 | 放好後把手臂移到**結束位置**（見下面），再按 → |

- **放置的結束位置（照模擬，程式會檢查）**：
  - 這一堆的第 1–3 顆：移到**下一顆的準備夾取位置**：盒堆靠手臂這一側、夾爪離盒堆中心 12 cm 以內（模擬是退後約 8–9 cm）、
    夾爪高度至少 12 cm（模擬是 13 cm）、夾爪打開（≥ 50，模擬是 100）而且沒夾東西、手腕已經轉到夾取的角度。下一條就從這裡開始夾。
  - 第 4 顆（最後一顆）：回到**休息姿勢**（`[-8.5, -101.5, 96.8, 79.3, 86.5, 0.4]`），每個關節差 10° 以內。
  - 還沒到就按 →：不會結束，終端機印出差什麼（例如 `raise the gripper (TCP 9 cm, needs 12)`），到位後再按一次 →。
  - 第幾顆由資料集裡已存的條數算（第 i 條是這堆的第 (i mod 4) + 1 顆），每條開始時終端機會印出來，跟你的隨機表對一下。
    所以失敗丟掉的條數不影響；但一堆一定要錄滿 4 條再換下一堆。
  - 錄製時間（`--dataset.episode_time_s`）用完時還沒到結束位置：這條**丟掉**，重錄。常發生的話把時間調長。
  - 要關掉檢查：`--weight_sort.check_end_pose=false`。
- 抬起的門檻（8 cm、從夾住那一刻算）和部署時 `weight_sort` 判斷「夾起來了」的規則一樣，所以模型學到的夾取結束點就是部署時程式接手的點。
- 程式接手後**放開 leader**，不要跟著動；對齊時才再拿起來。
- 夾爪的力道：程式秤重時維持你夾住時的夾爪指令，不會再夾更緊。

**條數**：**80 條 = 20 次完整（20 堆 × 4 層）**，重、輕各 40 條（2026-12-08 決定）。一條 episode 是一顆盒子，一次完整是一整堆 4 顆分完。放置區的狀態（空的或已經有 1 顆）跟著疊放順序自然變化。

**夾的方式**（跟模擬一致）
- 夾爪側面靠近盒子，用夾爪**前端**夾盒身，大約夾進 2 cm，不要夾到盒蓋。
- 抬起後盒子在夾爪裡有點斜是正常的，模擬裡也一樣。
- 夾爪不要夾太緊：模擬裡夾越緊，盒子越會被擠向夾爪前端、甚至掉出去。

## 4. 怎麼錄

一個 session 錄完這一輪（80 條），進**同一個資料集**；中途停了、或之後要補錄，加 `--resume=true` 接著錄（一堆要錄滿 4 條，程式靠條數算第幾顆）。

```bash
lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="{ front: {type: opencv, index_or_path: <front>, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: <wrist>, width: 640, height: 480, fps: 30, fourcc: MJPG} }" \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=<leader id> \
  --enable_torque_estimator=true --estimation_method=ekf --use_static_gate=false \
  --weight_sort.pose_file=sim/weigh_pose_camup_orange_robot.json \
  --weight_sort.masses_g='[30,50]' --weight_sort.heavy_bin=right \
  --dataset.repo_id=<hf 帳號>/weight_sort_full --dataset.root=~/datasets/weight_sort_full \
  --dataset.single_task="Sort the object by weight" \
  --dataset.num_episodes=80 --dataset.episode_time_s=90 --dataset.reset_time_s=20 \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.push_to_hub=true --dataset.private=true --display_data=true
```

- `--weight_sort.pose_file` 打開整段模式。它要求 `--estimation_method=ekf --use_static_gate=false`（和 E033 一樣），不能和 `--episode_start_pose_file` 一起用。
- `--dataset.episode_time_s` 是上限，不含對齊的時間；平常用 → 鍵結束每一條。

**開始時、每 10 條**（`--weight_sort.empty_reference_every`）：終端機要你確認夾爪是空的，按 Enter；follower 移到秤重姿勢、夾爪閉合，做一次空夾爪秤重（不錄進資料集，存進 `weight_sort_episodes.jsonl`，分類器用來扣掉當天的漂移）。做完把 leader 對齊 follower 才會繼續。

**每一條**：
1. 終端機問這顆盒子的重量（30 或 50），照隨機表輸入，並印出要放哪一區（重 → 右、輕 → 左）。
2. 開始錄。用 leader 夾住最上面那顆、往上抬；抬到 8 cm 以上維持 0.5 秒，程式接手，終端機印出 `Lifted`。放開 leader。
3. 程式移到秤重姿勢、秤重（約 12 秒，含移過去）。
4. 終端機顯示每個關節「leader − follower」的差距；把 leader 擺到都在 3° 以內，**leader 夾爪比 follower 更閉合**，保持 1 秒。這段不錄。
5. 印出 `Aligned`：用 leader 把盒子放到該區、鬆開，移到結束位置（第 1–3 顆：下一顆的準備夾取位置；第 4 顆：休息姿勢），按 → 結束。
6. 重置時間：同一堆的第 1–3 顆之後，盒堆和放置區不用動，**手臂也不要動**（停在準備位置，下一條從這裡開始）；
   第 4 顆之後才照隨機表把 4 顆疊回去、清空放置區，手臂留在休息姿勢。

- 在放置開始前就結束（例如夾取失敗、按了 →）：這一條**自動丟掉**，不會存。要重錄目前這條按 ←。
- 如果結束時程式正控制手臂（秤重中時間到、對齊時按了 →），終端機會要你先把 leader 對齊 follower，才進入重置時間，follower 才不會突然跳到 leader 的位置。
- 兩條之間**不要**關掉 `lerobot-record` 再重開，重開時 follower 會短暫關掉力矩，夾著的盒子會掉。
- 【未驗證】這個流程只用假資料測過程式邏輯（`tests/robots/so_follower/test_weight_sort_episode.py`），還沒上機。第一次先錄 2–3 條，用 §6 的 `split` 切開，看切點對不對。

隨機表（錄之前產生一次，存起來照著疊；L = 30 g、H = 50 g，由上到下）：

```bash
python -c "
import random
for i in range(20):
    s = ['L', 'L', 'H', 'H']; random.shuffle(s); print(f'stack {i}: top ->', ' '.join(s))
" | tee ~/datasets/stack_order.txt
```

**存了什麼**：`~/datasets/weight_sort_full/` 是完整的錄影（`observation.state` 124 維、`observation.hpi`、兩個相機），旁邊的
`weight_sort_episodes.jsonl` 每條一行：段落的起訖幀、重量、輕重、放哪區、每一下秤重的力平均；空夾爪秤重也各一行。
這個檔案會跟著資料集一起上傳。**不要手動改它**，切分和分類器都靠它。

另外在 `~/datasets/weight_sort_full_notes.csv` 記下 episode 編號、盒堆第幾層、放置區原本有幾顆、成功與否、備註。

## 5. 上傳到 Hugging Face

指令有 `--dataset.push_to_hub=true --dataset.private=true`，session 結束時會自動上傳到 `<hf 帳號>/weight_sort_full`（私人）。

- 到 `https://huggingface.co/datasets/<hf 帳號>/weight_sort_full` 確認是 **Private**、episode 數正確、有 `weight_sort_episodes.jsonl`。
- 自動上傳失敗時（例如網路斷了），資料還在本機，用 LeRobot 自己的上傳補傳（`hf upload` 不會建立 LeRobot 需要的版本 tag）：

  ```bash
  python - <<'PY'
  from lerobot.datasets import LeRobotDataset
  ds = LeRobotDataset("<hf 帳號>/weight_sort_full", root="/home/<使用者>/datasets/weight_sort_full")
  print(ds.meta.total_episodes, "episodes")
  ds.push_to_hub(private=True)
  PY
  ```
- 本機的 `~/datasets/weight_sort_full` 先不要刪，等 §6 的資料集做完、確認雲端版本可以讀。

## 6. 做成訓練用的資料集、訓練分類器

在 Thor 上（有本機的 `~/datasets/weight_sort_full`）：

```bash
# A（分段版）：夾取 + 放左/放右，移到秤重和秤重拿掉；state 只留 6 個關節角度，和模擬一樣，可以和 coconut19/weight_sort_sim 合併
python scripts/hpi_weight_sort_dataset.py split --root ~/datasets/weight_sort_full \
  --output ~/datasets/weight_sort_split --repo_id <hf 帳號>/weight_sort_split --push

# B1（整段版，只用實機）：state 10 維 = 6 個關節角度 + shoulder_lift、elbow_flex 速度（deg/s）+ weighed + is_heavy
#   action 13 維 = 6 個關節目標 + 7 個階段（one-hot：pick、to_weigh、weigh_rest、weigh_up、weigh_top、weigh_down、place）
#   旗標：最後一下往下結束前 0/0，之後 1/輕重
python scripts/hpi_weight_sort_dataset.py flags --root ~/datasets/weight_sort_full \
  --output ~/datasets/weight_sort_full_flags --repo_id <hf 帳號>/weight_sort_full_flags --push

# 分類器：依 session 交叉驗證，和中間值門檻比；模型存在 outputs/weight_classifier/<時間>/
python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full
# 只用秤重的第一下往上：
python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full --features fz_slef_up_s0 fz_up_s0
```

**只秤 1 下的 B1（模型自己秤重，2026-12-08）**：錄的時候秤 2 下，事後剪成 1 下。

```bash
# 把第 2 下剪掉（剪接點手臂都停在秤重姿勢，前後接得起來）；秤重前本來就只停 1 秒（0.5 + 第一下前的 0.5），不用再剪
python scripts/hpi_weight_sort_dataset.py flags --keep_strokes 1 --root ~/datasets/weight_sort_full \
  --output ~/datasets/weight_sort_full_flags_1stroke --repo_id <hf 帳號>/weight_sort_full_flags_1stroke --push

# 分類器只用第 1 下。模型有輸出階段（部署時依模型的階段切往上、往下）：用預設的時間表切法
python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full \
  --features fz_slef_up_s0 fz_slef_down_s0 fz_up_s0 fz_down_s0
# 備用：部署時改用夾爪高度切（模型沒有階段輸出，或階段切不出來）
python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full \
  --segmentation height --features fz_slef_up_s0 fz_slef_down_s0 fz_up_s0 fz_down_s0
```

- 先比較 `cv.json`：「2 下」（預設特徵）和「只用第 1 下」（`_s0`）的正確率。1 下夠準，才值得訓練 1 下版的 B1；不夠準就用 2 下版（`flags` 不加 `--keep_strokes`）。
- **為什麼 state 有速度**：只秤 1 下時，手臂往上、往下會經過同樣的關節角度，模型只看一幀分不出方向；速度的正負號就是方向（E033 實機錄影：轉動時 96–97% 一致，停著時是 0）。
- **為什麼 action 多 7 個階段**：模型自己輸出「現在在哪個階段」，部署時程式靠它知道秤重做到哪、哪幾幀是往上／往下（夾爪高度當安全檢查）。階段標籤由錄製時的段落和每一下的起訖幀算出來，`weighed` 變 1 的那一幀起就是 `place`。
- **為什麼 `weighed` 在往下結束就變 1**：不然「剛到秤重姿勢、還沒秤」和「秤完回到底部」都是停在同一個姿勢、旗標都是 0，模型分不出下一步要往上還是去放。
- 錄的時候秤 2 下、開頭停 0.5 秒（2026-12-08，從 E033 的 3 下、2 秒縮短：E033 的力讀數到姿勢後第一個 0.25 秒就穩定了）。剪成 1 下在做資料集時處理，分類器用的力讀數不受影響。`--pre_stroke_hold_s` 只在要再縮短開頭停的時間時才用。
- 每條的 `weight_sort_episodes.jsonl` 同時存兩種切法（`strokes` / `strokes_height`）和每一下的起訖幀（`stroke_blocks`），所以同一份資料兩種都能算。

- 影片會重新編碼，要一段時間。原始的 `weight_sort_full` 不會被改。
- 分類器看 `cv.json`：`classifier_accuracy` 沒有比 `threshold_accuracy` 好，就不要用分類器（部署時不給 `--strategy.classifier_path`，用秤重 session 的門檻）。
- 只有一個 session 時，交叉驗證會改成一次留一條（`scheme` 會寫），正確率會偏高；最好分兩天以上錄。
- **夾爪讀數還沒校正**：模擬夾住時讀數約 46–49，實機約 28–32。A 合併模擬和實機訓練前要注意。

訓練和部署見 `THOR_TODO.md` §9、§10；模擬資料見 `sim/BREV.md` §8.1。
