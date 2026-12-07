# 實機資料收集：疊放盒子的重量分類（orange_robot，Thor）

建立日期：2026-12-07　｜　branch `groot-n1.7-force`　｜　對應文件：`THOR_TODO.md` §4、§6–§8、`sim/BREV.md`（模擬資料）

這份說明實機要怎麼錄 GR00T 的示範資料、錄完怎麼上傳到 Hugging Face，讓實機資料和 `sim/` 產生的模擬資料是同一個任務、同樣的擺設。
環境安裝、遙控、秤重校正照 `THOR_TODO.md` §1–§7，這裡不重複。標 **【未驗證】** 的步驟還沒在 Thor 上跑過。

## 0. 開始前要先決定的事

這幾項跟 `THOR_TODO.md` §8（2026-12-01 的設計）或模擬不一樣，錄之前要決定，決定了寫進 journal：

| 項目 | 模擬目前的做法 | `THOR_TODO.md` §8 | 本文件的建議 |
| --- | --- | --- | --- |
| 任務形式 | 4 顆盒子疊在一起，一次拿最上面的，放到左右兩區、每區最多疊 2 顆 | 桌上一次只放一個物品，放進箱子 | 照模擬（實機擺設配合模擬，2026-12-07 決定） |
| 輕重放哪邊 | 重（50 g）放右、輕（30 g）放左 | 輕重隨機分到左右，只靠指令決定 | **待決定**：盒子裡的豆子看得到，量不同的話模型可能從外觀學到捷徑 |
| 每顆的夾取起點 | 第 1 顆從休息姿勢；第 2–4 顆從上一次放完的「準備夾取位置」 | 固定的起始姿勢 | 用遙控錄時，起點就是上一條結束時手臂的位置，見 §3 |
| 秤重姿勢的手腕 | 手腕轉到相機朝上（wrist_roll −90°） | E033 的姿勢（wrist_roll 約 +91°） | 重新存一個 −90° 的姿勢檔，見 §2 |
| 資料欄位 | `observation.state` 6 維（6 個關節角度） | 124 維（角度、電流、負載、速度）加 `observation.hpi` 力估計 9 維 | **待決定**：兩邊欄位不同就不能合併成一個資料集，見 §6 |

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

**秤重姿勢檔（一次就好）**：模擬的秤重姿勢是 E033 的姿勢，但手腕轉到相機朝上（wrist_roll −90°）。
用 `THOR_TODO.md` §7.2 的方法存一個新的姿勢檔 `weigh_pose_camup_orange_robot.json`：手臂擺到 E033 的姿勢，只把手腕轉到相機朝上。
存完打開檔案，確認 `wrist_roll` 接近 −90，其他關節和 `experiments/e033/weigh_pose_orange_robot.json` 接近。

```bash
python scripts/hpi_weigh_routine.py set_pose \
  --robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_camup_orange_robot.json
```

## 3. 錄什麼

指令文字必須和模擬**一字不差**，模型靠它分辨任務：

| 指令 | 從哪裡開始 | 到哪裡結束 |
| --- | --- | --- |
| `Pick up the object` | 上一條結束的位置（第一條是休息姿勢） | 夾住盒堆最上面那顆、抬高約 8 cm |
| `Place the object in the left bin` | 秤重姿勢，盒子在夾爪裡 | 盒子放在左區（墊高台上，或疊在已經放好的那顆上），夾爪退開 |
| `Place the object in the right bin` | 同上 | 放在右區 |

**條數（建議，第一輪訓練後再調整）**

| 指令 | 條數 | 為什麼 |
| --- | --- | --- |
| 夾取 | 48 | 12 堆 × 4 層，每一層的高度各 12 條 |
| 放左 | 24 | 放在空的墊高台上 12 條、疊在 1 顆上 12 條 |
| 放右 | 24 | 同上 |

**夾的方式**（跟模擬一致）
- 夾爪側面靠近盒子，用夾爪**前端**夾盒身，大約夾進 2 cm，不要夾到盒蓋。
- 抬起後盒子在夾爪裡有點斜是正常的，模擬裡也一樣。
- 夾爪不要夾太緊：模擬裡夾越緊，盒子越會被擠向夾爪前端、甚至掉出去。

## 4. 怎麼錄

`lerobot-record` 一個 session 只能錄一種指令，所以分三個 session：夾取、放左、放右。三個 session 錄進**同一個資料集**，第一個建立，之後的加 `--resume=true`。

### 4.1 夾取 session

```bash
lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="{ front: {type: opencv, index_or_path: <front>, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: <wrist>, width: 640, height: 480, fps: 30, fourcc: MJPG} }" \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=<leader id> \
  --enable_torque_estimator=true --estimation_method=ekf --use_static_gate=false \
  --dataset.repo_id=<hf 帳號>/weight_sort_stack --dataset.root=~/datasets/weight_sort_stack \
  --dataset.single_task="Pick up the object" \
  --dataset.num_episodes=48 --dataset.episode_time_s=15 --dataset.reset_time_s=20 \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.push_to_hub=true --dataset.private=true --display_data=true
```

每一條：
1. 用 leader 把最上面那顆夾起、抬高約 8 cm，停住。
2. 重置時間：用手把盒子從夾爪拿下來放到旁邊，手臂停在盒堆上方附近（下一條的起點，跟模擬的「準備夾取位置」接近）。
3. 4 顆都拿完後，照隨機表重新疊一堆，手臂回休息姿勢。

隨機表（錄之前產生一次，存起來照著疊；L = 30 g、H = 50 g，由上到下）：

```bash
python -c "
import random
for i in range(12):
    s = ['L', 'L', 'H', 'H']; random.shuffle(s); print(f'stack {i}: top ->', ' '.join(s))
" | tee ~/datasets/stack_order.txt
```

### 4.2 放置 session（左、右各一次）

和夾取一樣的指令，改這幾個參數：

```bash
  --resume=true --dataset.num_episodes=24 \
  --dataset.single_task="Place the object in the left bin" \
  --episode_start_pose_file=weigh_pose_camup_orange_robot.json
# 右邊：--dataset.single_task="Place the object in the right bin"
```

每一條（`THOR_TODO.md` §8.2「放置 session 的流程」）：
1. follower 自己移到秤重姿勢，夾爪打開。
2. 把盒子放進夾爪（用夾取時的夾法：前端、約 2 cm），按 Enter，夾爪夾緊。
3. 把 leader 擺到跟 follower 差距都在 3° 以內，**leader 夾爪比 follower 更閉合**，保持 1 秒。
4. 用 leader 把盒子放到該區，鬆開、往後退開。
5. 重置時間：把該區整理成下一條要的狀態，空的或已經有 1 顆。12 條空的、12 條有 1 顆，順序打亂。

兩條之間**不要**關掉 `lerobot-record` 再重開，重開時 follower 會短暫關掉力矩，夾著的盒子會掉。

### 4.3 每條都要記

在 `~/datasets/weight_sort_stack_notes.csv` 記下 episode 編號、指令、盒子重量、盒堆第幾層或放置區原本有幾顆、成功與否、備註。分析失敗時要用。

## 5. 上傳到 Hugging Face

**自動上傳**：上面的指令有 `--dataset.push_to_hub=true --dataset.private=true`，每個 session 結束時會自動上傳到 `<hf 帳號>/weight_sort_stack`，而且是私人的。

**確認**
- 到 `https://huggingface.co/datasets/<hf 帳號>/weight_sort_stack`，確認是 **Private**、episode 數是 48、72、96（每個 session 結束後累加）。
- 在別的電腦上試讀一次：

  ```bash
  python -c "
  from lerobot.datasets import LeRobotDataset
  ds = LeRobotDataset('<hf 帳號>/weight_sort_stack')
  print(ds.meta.total_episodes, ds.meta.total_frames, list(ds.meta.features))"
  ```

**自動上傳失敗時（例如網路斷了）**：資料還在 `~/datasets/weight_sort_stack`，用 LeRobot 自己的上傳補傳。它會一起建立 LeRobot 讀資料需要的版本 tag，`hf upload` 不會建：

```bash
python - <<'PY'
from lerobot.datasets import LeRobotDataset
ds = LeRobotDataset("<hf 帳號>/weight_sort_stack", root="~/datasets/weight_sort_stack")
print(ds.meta.total_episodes, "episodes")
ds.push_to_hub(private=True, upload_large_folder=True)
PY
```

【未驗證】這段補傳在 Thor 上還沒跑過。`root` 如果不接受 `~`，改成完整路徑 `/home/<使用者>/datasets/weight_sort_stack`。

**本機備份**：上傳成功後，`~/datasets/weight_sort_stack` 先不要刪，等訓練用過、確認雲端的版本可以讀再說。

## 6. 跟模擬資料一起訓練之前

- **欄位不同**：開了力估計錄的實機資料，`observation.state` 是 124 維，加上 `observation.hpi`；模擬只有 6 維。合併工具要求欄位完全一樣，所以實機和模擬目前不能直接合成一個資料集。兩個做法要選一個：
  1. 從實機資料轉出一份只留 6 個關節角度和兩個相機的版本，跟模擬合併。原始的 124 維版本保留，之後的力估計實驗要用。
  2. 錄的時候關掉力估計，直接錄 6 維。但這樣就沒有力的資料了。
- **夾爪讀數還沒校正**：模擬夾住時讀數約 46–49，實機約 28–32。同一個夾法，兩邊的數字不同，合併訓練前最好先校正。
- **輕重和左右**：見 §0。模擬目前固定重放右、輕放左。

模擬資料的產生和上傳見 `sim/BREV.md` §6.4、§8.1。
