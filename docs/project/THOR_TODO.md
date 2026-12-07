# Thor 待辦清單（branch `groot-n1.7-force`）

建立日期：2026-12-01　｜　手臂：`orange_robot`（SO-101 follower，Jetson AGX Thor）　｜　對應文件：`TODO_weight_sorting.md`、`EXPERIMENT_JOURNAL.md` E032、`PROPOSAL_tilted_whiteboard_force_vla.md`

這份清單照執行順序排列。每一步都寫了「怎麼確認做對了」。標 **【未驗證】** 的地方是在 Mac 上沒辦法確認、要在 Thor 上第一次試的。

## 0. 這個 branch 是什麼、和 Thor 上現有環境的關係

- `groot-n1.7-force` = 官方 LeRobot（2026-11-30 的 main，0.7.1）+ 我們的力估計功能（從 `groot-n1.5` 搬過來）。GR00T 直接用官方的 N1.7；這個 branch 沒有 N1.5。
- 官方這段時間的大改動，會影響 Thor 的有：
  - 馬達通訊換成 Rust 的 `rustypot` 套件（`lerobot[feetech]` 會裝）。電流、負載、速度的解碼方式和舊版一樣（已對照原始碼確認），所以力估計的輸入不變。
  - 套件版本：transformers 5.22、torch 2.7–2.15、numpy 2.0–2.2。
  - 顯示可以選 Rerun 或 Foxglove（`--display_mode`，預設 rerun）。我們的 SO-arm 版面（Contact 分頁）只在 Rerun 下出現。
  - `lerobot-rollout` 的推論設定改了，指令以這份文件為準，不要用舊的 rollout 指令。
- **Thor 上現有的 micromamba 環境 `lerobot`（E032 用的）不要動**，留著重現 E032。這份清單建一個新環境 `lerobot07`，程式也 clone 到新的資料夾。
- 校正檔的位置和舊版相同（`~/.cache/huggingface/lerobot/calibration/robots/so_follower/`），新舊環境共用，不用重新校正。

---

## 1. 系統檢查

```bash
cat /etc/nv_tegra_release      # 預期 R39（JetPack 7.2）
nvidia-smi                     # 預期 CUDA 13.x、NVIDIA Thor
df -h ~                        # 預留 40 GB 以上：環境約 10 GB、GR00T N1.7 + Cosmos-Reason2-2B 權重約 10 GB、資料集
sudo nvpmodel -m 0 && sudo jetson_clocks   # 最高效能模式；量推論速度前一定要做
```

- [ ] JetPack / CUDA 版本記下來（之後寫進 journal）
- [ ] 磁碟空間足夠

## 2. 取得程式碼

```bash
cd ~
git clone https://github.com/Allenwang2004/Lerobot_force.git Lerobot_force
cd Lerobot_force
git checkout groot-n1.7-force
git log -1 --oneline          # 記下 commit，之後每個實驗都要對應到它
ls src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf   # URDF 現在有進 git，應該存在
```

- [ ] URDF 存在（以前 `.gitignore` 排除了它，Thor 上是手動複製的；現在不用了）

## 3. 建立 micromamba 環境 `lerobot07`

pinocchio 和 casadi 一定要用 conda-forge 版本。pip 的 `pin` 沒有 `pinocchio.casadi`，EKF 會**靜默退回 LPF**（E032 踩過）。

```bash
micromamba create -y -n lerobot07 -c conda-forge \
  "python=3.12" "blas=*=openblas" "pinocchio>=3.9,<4.0" "casadi>=3.7" \
  "coal-python>=3.0" "eigenpy>=3.0" "scipy>=1.14" "ffmpeg>=7" pip
micromamba activate lerobot07
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # environment.yml 也設這個；寫進 ~/.bashrc 或每次啟動時設
```

### 3.1 PyTorch（先裝，避免被其他套件裝成 CPU 版）

E032 的環境是 `torch 2.11+cu130`，用 uv 從 PyPI 裝的。先看舊環境實際裝了什麼，照同一個方式裝：

```bash
micromamba run -n lerobot python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

- 方式 A（和 E032 相同，PyPI 的 aarch64 CUDA 13 wheel）：
  ```bash
  pip install "torch==<舊環境的版本>" "torchvision==<舊環境的版本>"
  ```
- 方式 B（方式 A 抓到 CPU 版時才用）：NVIDIA Jetson AI Lab 的套件來源（官方 GR00T-on-Thor 教學用這個，裝的是 torch 2.10）：
  ```bash
  pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130
  ```

確認：
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
- [ ] `torch.cuda.is_available()` 是 `True`，裝置是 NVIDIA Thor
- [ ] 版本在 2.7 到 2.15 之間（新版 LeRobot 的要求）

### 3.2 LeRobot 本體

```bash
cd ~/Lerobot_force
pip install -e ".[hardware,feetech,viz,dataset,groot,test]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 再檢查一次 torch 沒有被換掉
```

- [ ] 裝完 torch 版本沒有變、CUDA 仍可用。**如果被換掉**：重做 3.1，再用 `pip install -e ".[...]" --no-deps` 之後手動補缺的套件
- [ ] **【未驗證】** `torchcodec` 在 aarch64 要 0.11 以上；如果裝不起來或讀影片失敗，先記下錯誤訊息（錄資料不用它，訓練資料集讀取才需要）
- [ ] **【未驗證】** `rustypot` 在 aarch64 有沒有預編譯的 wheel；沒有的話 pip 會用 Rust 編譯，需要先 `curl https://sh.rustup.rs -sSf | sh`

### 3.3 確認力估計環境

```bash
python -c "import pinocchio, pinocchio.casadi, casadi; print(pinocchio.__version__, casadi.__version__)"
python -m pytest tests/robots/so_follower -q
```

- [ ] `pinocchio.casadi` import 成功
- [ ] so_follower 測試全部通過（Mac 上的結果見 §11）

## 4. Hugging Face 登入與 GR00T 權限

```bash
hf auth login --force
hf auth whoami                 # 要印出你的帳號
```

- [ ] 到 https://huggingface.co/nvidia/Cosmos-Reason2-2B 接受授權條款。每個 GR00T N1.7 模型都會載入它，沒有權限會出現 401（CLI 可能顯示成 "not found"）。NVIDIA 的教學說這是自動核准。
- [ ] 確認下載得到：
  ```bash
  hf download nvidia/Cosmos-Reason2-2B --repo-type model --include "config.json"
  hf download nvidia/GR00T-N1.7-3B --include "config.json"
  ```

## 5. 離線檢查：新環境的力估計和 E032 一致

不用接手臂。用 repo 裡的 E032 資料重跑分析，數字要和 journal 一樣：

```bash
python scripts/hpi_weigh_while_moving.py \
  --dataset_repo_id local/weigh_test2 --dataset_root experiments/e032/datasets/weigh_test2 \
  --holding_gripper_range 25 40 --true_mass_g 123.5
```

- [ ] 輸出 5 次夾取、中位數 287 g（E032：287 g，222–325 g）
- [ ] 不一樣的話**先停下來**，代表新版套件改變了讀資料的方式，不要往下做

## 6. 接上手臂：遙控 + Rerun

```bash
lerobot-find-port        # 確認 follower / leader 的 port
lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=<leader id> \
  --enable_torque_estimator=true --estimation_method=ekf --use_static_gate=false \
  --display_data=true
```

- [ ] 啟動 log 有 `EKF backend initialized`，沒有 `falling back to LPF`
- [ ] 沒有被要求重新校正（校正檔共用；如果被要求，代表找不到 `orange_robot.json`，先停下來確認路徑，不要直接重新校正）
- [ ] Rerun 右邊有「Contact」和「Joints」兩個分頁；Joints 頁每個關節有 tau_ext、tau_motor 等曲線
- [ ] 夾一個東西上下移動，`tcp/wrench/fz` 有明顯變化（和 E032 一樣）
- [ ] 控制迴圈的速度：終端機的 `Teleop loop time` 和結束時的 timer 摘要。每一步要讀 4 個暫存器（位置、電流、負載、速度），新版的 `rustypot` 可能比舊版快或慢，記下來

## 7. 秤重 A 階段：E033 校正實驗（不需要模型）

### 7.1 準備
**2026-12-02 修改：只有 30 g 和 50 g 兩個重量**（原本 0／50／100／150／200／300 g）。兩者只差 20 g，比 E032 的雜訊小，很可能分不出來；這一節先當可行性測試。細節和沒通過時的備案見 `TODO_weight_sorting.md` A3。

- [ ] 一樣的有蓋容器 2 個（選做的 80 g 用第 3 個），料理秤
- [ ] 30 g、50 g 各放進一個容器，**固定不會晃**；用秤量「容器 + 重量」的實際值
- [ ] 選做：30 g + 50 g 放同一個容器（約 80 g），多一個點看線性

### 7.2 存秤重姿勢（一次就好）

```bash
python scripts/hpi_weigh_routine.py set_pose \
  --robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_orange_robot.json
```
力矩會關掉，用手扶著手臂到秤重姿勢（夾爪前方、上方至少 10 cm 空間），按 Enter。

### 7.3 第一次空跑（慢、短行程）

```bash
python scripts/hpi_weigh_routine.py measure \
  --robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_orange_robot.json \
  --session dryrun --label empty --stroke_height_m 0.04 --stroke_duration_s 2.0
```
- [ ] 動作方向正確（往上抬、再放下），沒有撞到東西
- [ ] log 有 `Estimator: EKF, static gate False`
- [ ] 沒問題再用預設行程 10 cm 跑一次

### 7.4 E033 正式量測

先量 `empty`，然後 30 g 和 50 g **各 10 次、順序打亂**（E028 發熱）。每 10 次左右再量一次 `empty`。

30 g 用 `--label baseline`（輕的參考），50 g 用 `--label heavy_ref`（重的參考）。兩者都量到 2 次以上後，每量一次參考，腳本會印出兩者的平均、中間值門檻和分開程度（`separation`，以標準差為單位，越大越好分）。分類時用中間值門檻，不會有 UNSURE。

先產生量測順序並存下來，照著做：
```bash
S=e033_$(date +%Y%m%d)
mkdir -p outputs/weigh_routine/$S
python -c "import random; s=['baseline']*10+['heavy_ref']*10; random.shuffle(s); print('\n'.join(f'{i}: {w}' for i, w in enumerate(s)))" \
  | tee outputs/weigh_routine/$S/order.txt
```

```bash
python scripts/hpi_weigh_routine.py measure ... --session $S --label empty                         # 開始時、之後每 10 次
python scripts/hpi_weigh_routine.py measure ... --session $S --label baseline --true_mass_g <30 g 實測>
python scripts/hpi_weigh_routine.py measure ... --session $S --label heavy_ref --true_mass_g <50 g 實測>
python scripts/hpi_weigh_routine.py measure ... --session $S --label m80      --true_mass_g <實測>   # 選做，x5
```
（`...` = `--robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_orange_robot.json`）

20 次加上 empty，每次約 1 分鐘，大約 30–40 分鐘。

- [ ] 結果在 `outputs/weigh_routine/$S/`：每次一個資料夾（frames.csv、strokes.csv、config.json），加上 `summary.csv`
- [ ] 每次量測記下開始時間；能的話記馬達溫度
- [ ] 分析（可以把 `summary.csv` 給我）：
  - 30 g、50 g 各自的平均和標準差（`delta_fz_slef_up`、`delta_fz_up`）
  - 兩者分布有沒有重疊；用中間值當門檻時各自的正確率
  - 依標準差推算：要穩定分開，兩個重量至少要差多少
- [ ] 決定分類用哪個特徵和門檻，寫進 journal E033

### 7.5 A 階段通過條件（TODO_weight_sorting.md）
- [ ] 30 g 和 50 g 各 10 次，用中間值當門檻，**各自至少 9／10 正確**，而且分布不重疊
- [ ] 沒通過：照 `TODO_weight_sorting.md` A3 的備案（增加秤重次數／行程 → 換差距大的組合 → 改成「有沒有東西」）；**決定之前不要進 §8 錄示範**，因為放置示範要用哪兩個容器取決於這裡

## 8. 錄 GR00T 示範資料（A 階段通過後）

**2026-12-08 起改用整段錄製：一顆盒子一條 episode（遙控夾取 → 程式秤重 → 遙控放置），步驟見 `REAL_DATA_COLLECTION.md` §3–§6。**
錄完再切成分段版（方法 A）和加了輕重欄位的整段版（方法 B1）。下面 §8.1–§8.2 是舊的分段錄法，留著參考，不再使用。

詳細設計見 `TODO_weight_sorting.md` B 階段、C 節。

### 8.1 錄什麼（2026-12-01 決定）

**任務範圍：一次分類一個物品。** 桌上永遠只有一個待分類的物品；不做「把一堆物品分完」。

| 指令 | 條數 | 每條長度（約） | 起點 |
|---|---|---|---|
| Pick up the object | 50 | 15 秒 | 固定的起始姿勢，物品在桌上 |
| Place the object in the left bin | 25 | 15 秒 | 秤重姿勢，物品在夾爪裡 |
| Place the object in the right bin | 25 | 15 秒 | 秤重姿勢，物品在夾爪裡 |
| **合計** | **100** | | 純錄製約 25 分鐘，含重置約 2 小時 |

依據：`AGENT_GUIDE.md` 建議每個任務先錄 50 條、訓練看結果再擴充；E016 擦拭資料集 60 條。夾取最難（起點會變），給完整 50 條；放置從固定姿勢開始，左右各 25 條，兩邊一樣多，避免模型偏向某一邊。這不是 N1.7 驗證過的數字，第一輪訓練後再調整。

**錄的時候要做到：**
- [ ] 桌上只放一個物品
- [ ] 夾取：物品起點只在一個約 20 × 20 cm 的範圍內變化；用不同重量的容器輪流錄
- [ ] 夾取 session 的**前 3 條**：物品放在桌上用膠帶標記的固定位置（備案 A 要重播其中一條，見 §10.2）；膠帶留著不要撕
- [ ] 照 夾取 → 放左 → 放右 的順序錄，episode 編號才會是 0–49、50–74、75–99（§10.2 要用）
- [ ] 放置：**重的和輕的隨機分到左右**（例如左邊 25 條裡大約一半重、一半輕）。容器外觀一樣，模型只能靠指令決定左右，不能從物品學到捷徑
- [ ] 箱子的狀態要有變化：有時空的，有時已經有 1–3 個物品，左右不一定一樣多（部署時箱子會越放越滿）
- [ ] 同一個人操作，每條的節奏差不多；鏡頭位置和光線固定
- [ ] 錄的時候記下每條用的是哪個容器（重量）和起點位置；之後分析失敗時要用

**第一輪訓練之後：**
- 哪一段常失敗，就針對那一段再錄 10–20 條（`AGENT_GUIDE.md`）
- 實機評估：每個指令跑 10–20 次，夾取和放置的成功率分開記

### 8.2 怎麼錄

重點：
- 三種指令錄進**同一個資料集**（`lerobot-train` 一次讀一個資料集；每一幀都存了自己的指令文字，所以可以混在一起）：
  - 「Pick up the object」：從起始姿勢到夾起、抬高為止
  - 「Place the object in the left bin」／「Place the object in the right bin」：**從秤重姿勢開始**（用 `--episode_start_pose_file`，見下面「放置 session 的流程」）
- 每種指令一個 session：第一個 session 建立資料集，之後的 session 加 `--resume=true`、換 `--dataset.single_task`
- 錄的時候開力估計，資料集裡會有力的欄位；V0 訓練用不到，但之後 V4 要用，所以照樣存
- 資料透過 **Hugging Face 私人資料集**送到 Brev：每個 session 結束時自動上傳（`--dataset.push_to_hub=true --dataset.private=true`）

```bash
# 第一個 session（建立資料集）
lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30, fourcc: MJPG} }" \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=<leader id> \
  --enable_torque_estimator=true --estimation_method=ekf --use_static_gate=false \
  --dataset.repo_id=<hf 帳號>/weight_sort --dataset.root=~/datasets/weight_sort \
  --dataset.single_task="Pick up the object" \
  --dataset.num_episodes=<條數> --dataset.episode_time_s=<秒> --dataset.reset_time_s=<秒> \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.push_to_hub=true --dataset.private=true --display_data=true

# 之後的 session：同樣的指令，加 --resume=true，換 --dataset.single_task。
# 放置 session 另外加 --episode_start_pose_file（和秤重用的是同一個姿勢檔）：
#   --resume=true --dataset.single_task="Place the object in the left bin"  --episode_start_pose_file=weigh_pose_orange_robot.json
#   --resume=true --dataset.single_task="Place the object in the right bin" --episode_start_pose_file=weigh_pose_orange_robot.json
```

**放置 session 的流程**（`--episode_start_pose_file`，每條都會重複）：
1. follower 自己移到秤重姿勢，夾爪打開
2. 依照下面的隨機表，把該條要用的容器（重或輕）放進夾爪，按 Enter；夾爪夾緊。沒夾到（夾爪電流 ≤ 10）會自動打開，再放一次
3. 終端機顯示每個關節「leader − follower」的差距；把 leader 擺到差距都在 3° 以內，**leader 夾爪要比 follower 更閉合**（不然開始錄時 follower 會鬆開）；保持 1 秒
4. 開始錄這一條：用 leader 把物品放進箱子、退回
5. 重置時間：把箱子裡的東西整理成下一條要的狀態（有時空、有時 1–3 個）

follower 從頭到尾都維持力矩，不會掉下來。**不要**在兩條之間關掉 `lerobot-record` 再重開：重開時 follower 會短暫關掉力矩（`configure()`），夾著的物品會掉。

隨機表（每個放置 session 錄之前產生一次，存起來照著做）：
```bash
python -c "import random; s=['heavy']*13+['light']*12; random.shuffle(s); print('\n'.join(f'{i}: {w}' for i, w in enumerate(s)))"
```
- [ ] 相機的 `index_or_path` 用 `lerobot-find-cameras opencv` 確認
- [ ] `--use_static_gate` 錄資料和部署要一樣（E032）
- [ ] 條數和每條秒數照 §8.1（`--dataset.num_episodes`：夾取 50、左 25、右 25）
- [ ] 上傳後到 `https://huggingface.co/datasets/<hf 帳號>/weight_sort` 確認是 **Private**，episode 數正確
- [ ] 如果某次上傳失敗（網路），資料還在 `~/datasets/weight_sort`，之後補傳：
  ```bash
  hf upload <hf 帳號>/weight_sort ~/datasets/weight_sort --repo-type dataset --private
  ```
  **【未驗證】** 用 `hf upload` 手動上傳時，LeRobot 讀資料集要的版本 tag（`v3.0`）不會自動建立；能的話優先用 `lerobot-record` 的自動上傳

## 9. 在 Brev 訓練 N1.7（V0）

在 Brev 上做，不在 Thor。用 `docker/Dockerfile.groot-train`：image 裡只有程式和套件；資料集從 Hugging Face 下載，和模型權重一起快取在主機的資料夾；checkpoint 寫到主機的另一個資料夾。容器刪掉，這些都還在。

### 9.1 Brev 機器檢查
```bash
nvidia-smi                       # 驅動要支援 CUDA 13（右上角 "CUDA Version: 13.x"）：uv.lock 鎖的是 torch 2.15 + CUDA 13
docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi   # 確認容器看得到 GPU
df -h ~                          # image 約 15 GB【未驗證】，加上資料集、模型權重和 checkpoint
```
- [ ] CUDA 版本低於 13 的話**先停下來**：換一台驅動較新的機器，或另外處理 torch 版本（會改到套件版本，要先討論）

### 9.2 Build image
```bash
git clone https://github.com/Allenwang2004/Lerobot_force.git && cd Lerobot_force
git checkout groot-n1.7-force
docker build -f docker/Dockerfile.groot-train --build-arg GIT_COMMIT=$(git rev-parse HEAD) \
  -t lerobot-groot-train:$(git rev-parse --short HEAD) .
```

### 9.3 訓練
`HF_TOKEN` 要能讀你的私人資料集和 `nvidia/Cosmos-Reason2-2B`（在 https://huggingface.co/settings/tokens 建一個 read token）。訓練參數照官方文件 `docs/source/groot.mdx` 和 HF blog（N1.7 用相對動作、bf16）：

```bash
export HF_TOKEN=<read token>
TAG=$(git rev-parse --short HEAD)
RUN=groot17_v0_$(date +%Y%m%d_%H%M%S)
mkdir -p ~/hf_cache ~/outputs
docker run --rm -it --gpus all --shm-size=16g \
  -e HF_TOKEN \
  -v ~/hf_cache:/home/user_lerobot/.cache/huggingface \
  -v ~/outputs:/outputs \
  lerobot-groot-train:$TAG \
  lerobot-train \
    --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B --policy.embodiment_tag=new_embodiment \
    --policy.chunk_size=16 --policy.n_action_steps=16 \
    --policy.use_relative_actions=true --policy.relative_exclude_joints='["gripper"]' \
    --policy.use_bf16=true --policy.push_to_hub=false \
    --dataset.repo_id=<hf 帳號>/weight_sort \
    --steps=20000 --batch_size=64 --save_freq=2000 \
    --output_dir=/outputs/$RUN --job_name=$RUN
```
- [ ] 第一次用 `--steps=200 --save_freq=100`，確認能載入模型、loss 有下降、checkpoint 有寫出來，再跑完整的
- [ ] 用 `tmux` 開，避免 SSH 斷線就停止
- [ ] 記下 image tag（= commit）、`$RUN`、Brev 機型，寫進 journal
- [ ] 顯存不夠（OOM）的話：先降 `--batch_size`，**改了要記下來**（這是超參數）

### 9.3.1 兩種方法的訓練資料（2026-12-08）

訓練指令和上面一樣，只換 `--dataset.repo_id`（和 `--job_name`、`RUN` 的名字）：

| 方法 | 資料集 | 內容 |
|---|---|---|
| A（分段，三個指令） | 模擬 `coconut19/weight_sort_sim` + 實機 `<hf 帳號>/weight_sort_split`，合併成一個 | state 6 維 |
| B1（整段，一個指令 + 輕重欄位） | 只用實機 `<hf 帳號>/weight_sort_full_flags`（秤 1 下：`..._flags_1stroke`） | state 10 維：6 個關節角度 + shoulder_lift、elbow_flex 速度（`.vel_hw`，deg/s）+ `weighed`、`is_heavy`；action 13 維：6 個關節目標 + 7 個階段 one-hot |

- 實機資料要先用 `REAL_DATA_COLLECTION.md` §6 的腳本轉換：錄下來的 `observation.state` 是 124 維、關節角度不在最前面，N1.7 的相對動作會拿 state 的前 6 維當關節角度，直接拿來訓練會算錯。
- A 的合併：`lerobot-aggregate-datasets --src_repo_ids="[coconut19/weight_sort_sim, <hf 帳號>/weight_sort_split]" --dst_repo_id=<hf 帳號>/weight_sort_mixed ...`（用法見 `sim/BREV.md` §8.1 第 4 步）。【未驗證】模擬和實機影片的編碼可能不同，合併時影片時間基準不同會失敗（模擬合併時遇過，`sim/BREV.md` §8.1 有處理方法）。
- B1 的速度和兩個旗標放在 state 最後面，`state[:6]` 仍是關節角度。action 的 7 個階段放在 6 個關節目標後面，**訓練 B1 時要改成**
  `--policy.relative_exclude_joints='["gripper", "stage"]'`：階段維度維持原值，不減 state（action 比 state 長也可以，前提是多出來的都被排除）。
- B1 用 80 條實機資料（20 次完整，2026-12-08）；訓練不起來就補錄，或改用 ACT。
- 兩個方法的超參數（steps、batch size）用一樣的，比較才公平；要改先討論。

### 9.4 把模型帶回 Thor
兩種方式擇一：
- 上傳到 Hugging Face 私人模型 repo（和資料集一樣的流程）：
  ```bash
  hf upload <hf 帳號>/groot17_weight_sort_v0 ~/outputs/$RUN/checkpoints/last/pretrained_model --repo-type model --private
  ```
  Thor 上 `--policy.path=<hf 帳號>/groot17_weight_sort_v0`
- 或直接複製整個 `checkpoints/last/pretrained_model/` 資料夾到 Thor，`--policy.path=<資料夾路徑>`
- [ ] 訓練完把 Brev 機器停掉

## 10. 在 Thor 跑 N1.7 推論

指令來自官方 `docs/source/groot.mdx`。N1.7 用相對動作，要用 `--inference.type=rtc`：

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=<checkpoint 資料夾或 HF repo> \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.n_action_steps=8 \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="<和錄資料時一模一樣>" \
  --task="Pick up the object" \
  --duration=60 --device=cuda --display_data=true \
  --inference.type=rtc --inference.rtc.enabled=True \
  --inference.rtc.execution_horizon=8 --inference.queue_threshold=0
```
- [ ] 第一次先用第 9 步的試訓練 checkpoint，只確認能載入、會動、速度多少
- [ ] **【未驗證】** 推論速度。NVIDIA 用 Isaac-GR00T（不是 LeRobot）在 Thor 上量到 PyTorch 原生約 8 Hz（126 ms）；LeRobot 的數字要自己量
- [ ] `--inference.queue_threshold` 不要超過 5（官方文件）

### 10.1 重量分類（夾起 → 秤重 → 放左／右）

用 `scripts/hpi_sort_by_weight.py`：參數和 `lerobot-rollout` 一樣，另外加 `--strategy.type=weight_sort`。每一輪：
1. 模型用「Pick up the object」夾取；夾爪電流 > 10 持續 0.5 秒、而且夾爪比開始夾住時高 8 cm 以上（和整段錄製的切換點一樣），就判定夾起來了（30 秒內沒成功算失敗）
2. 暫停模型、清掉它還沒執行的動作；程式把手臂移到秤重姿勢、做和 E033 一樣的秤重動作，和 baseline 比較
3. 換成「Place the object in the left/right bin」，模型從秤重姿勢放置 15 秒
4. 回起始姿勢，等下一個物品

**開始前**（每天、每次開機都要）：用 `hpi_weigh_routine.py` 量一個新 session：`empty` 一次、`baseline` 5 次（輕的那個，例如 30 g）。只有兩個重量時，重的那個（例如 50 g）也要用 `--label heavy_ref` 量 ≥ 2 次（建議 5 次），分類才會用中間值門檻；只有 `baseline` 的話，輕的物品會落在 UNSURE、被重秤後依正負號隨機分邊。分類腳本會沿用這個 session 的秤重姿勢和動作參數，所以這個 session 要用 `--pose_file sim/weigh_pose_camup_orange_robot.json --n_strokes 2 --warmup_s 0.5`（和整段錄製同一個姿勢、同樣秤 2 下、開頭停 0.5 秒，2026-12-08；分類器也是用這個設定的資料訓練的）；空手參考則在分類開始時和每 10 輪自動重量一次（會提示你確認夾爪是空的）。

```bash
python scripts/hpi_sort_by_weight.py \
  --strategy.type=weight_sort \
  --strategy.weigh_session_dir=outputs/weigh_routine/<今天的 session> \
  --strategy.heavy_bin=right \
  --policy.path=<checkpoint 資料夾或 HF repo> \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B --policy.n_action_steps=8 \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="<和錄資料時一模一樣>" \
  --task="Pick up the object" --device=cuda \
  --inference.type=rtc --inference.rtc.enabled=True \
  --inference.rtc.execution_horizon=8 --inference.queue_threshold=0
```
- [ ] 每一輪終端機會問物品；輸入真實重量（例如 `200`）方便事後算正確率，直接 Enter 也可以，`q` 結束
- [ ] 結果：`outputs/weight_sort/<時間>/trials.csv`（每輪：夾取成功與否、秒數、判斷、z 分數、放到哪邊）和 `config.json`（所有參數、checkpoint、baseline、commit）
- [ ] `--strategy.heavy_bin` 要和你錄示範時的約定一致（示範裡左右只是指令，不知道輕重；這裡決定「重的放哪邊」）
- [ ] 可調的參數（第一次實測後再決定）：`--strategy.lift_min_m`（預設 0.08，從夾住那一刻的高度算）、`--strategy.grasp_hold_s`（0.5）、`--strategy.pick_timeout_s`（30）、`--strategy.place_duration_s`（15）、`--strategy.max_weigh_attempts`（UNSURE 時再秤，預設 2 次，之後依正負號決定）
- [ ] **【未驗證】** 整個流程只用假的模型和手臂測過；第一次上機先用第 9 步的試訓練 checkpoint，手放在急停（Ctrl+C）附近

### 10.1.1 B1（整段）和分類器

同一個 `scripts/hpi_sort_by_weight.py`，加：

```bash
  --strategy.episode_format=full --task="Sort the object by weight" \
  --strategy.heavy_bin=right \
  --strategy.classifier_path=outputs/weight_classifier/<時間>/model.json   # 不給就用秤重 session 的門檻
```

- `episode_format=full`：夾取和放置都用「Sort the object by weight」；程式組出 10 維 state（6 個關節角度、shoulder_lift 和 elbow_flex 的速度、`weighed`、`is_heavy`），和 `flags` 資料集一樣：夾取時 (0, 0)，分類完 (1, 輕重)，下一個物品歸零。要用 `--variant=V0`（預設）。
- `--strategy.classifier_path` 兩種方法都能用；trials.csv 的 `z_score` 欄位這時是 log-odds，`delta` 是「重」的機率。
- `--strategy.heavy_bin` 要和錄資料時一樣（整段錄製預設 `right`）。
- `--strategy.keep_grip_while_weighing=true`（預設）：秤重時夾爪維持模型夾住時的指令，跟整段錄製一樣；E033 的做法是夾到 `gripper_close_pos`，設 false 可以恢復。
- 判斷「夾起來了」：夾爪電流 > 10 持續 0.5 秒、夾爪比開始夾住時高 8 cm 以上（`--strategy.lift_min_m=0.08`），和錄資料時一樣。
- 【未驗證】只用假的模型和手臂測過（`tests/robots/so_follower/test_weight_sorting.py`）。

**模型自己秤 1 下（`--strategy.weigh_by=policy`，2026-12-08）**：用 `flags --keep_strokes 1` 的資料訓練的 B1，加：

```bash
  --strategy.episode_format=full --strategy.weigh_by=policy \
  --strategy.classifier_path=outputs/weight_classifier/<時間>/model.json
```

- **模型有輸出階段時（13 維 action，2026-12-08）**：程式自動偵測，以模型的階段為主：模型輸出過 `weigh_up`、`weigh_down`，又輸出 `place`，
  而且夾爪高度也確認做完了一下，才算秤完；用模型標成 `weigh_up`／`weigh_down` 的幀切往上、往下。這和錄製時的時間表切法對應，
  所以分類器用預設的 `--segmentation schedule`、只用第 1 下訓練：`--features fz_slef_up_s0 fz_slef_down_s0 fz_up_s0 fz_down_s0`。
- **高度檢查**：高度確認做完了一下、但模型 1 秒內還沒輸出 `place` → 照高度判定秤完；模型的階段切不出往上和往下 → 改用高度切
  （這時分類器的切法和訓練時不一樣，trials.csv 的 `done_by`、`cut_by` 會記下來）。模型輸出 `place` 但高度還沒確認 → 繼續等，到超時就算失敗。
- trials.csv 的 `policy_stages` 記下模型依序輸出過的階段；終端機也會印出每次階段改變。
- 模型沒有輸出階段（舊的 8／10 維 checkpoint）時，完全照高度判斷，分類器要用 `--segmentation height` 訓練。

- 整條 episode 都由模型控制，程式不接手：夾起來（同樣的 8 cm 規則）之後，程式開始餵力估計；手臂到秤重姿勢（5 個關節都在 5° 內）後，
  （沒有階段輸出時）看夾爪高度：上升 6 cm 以上、再回到原高度 1 cm 內，就算這一下做完（不等靜止，跟資料集裡 `weighed` 在往下結束就變 1 對齊）。依高度切出往上、往下，丟給分類器，旗標改成 (1, 輕重)，
  模型接著放置（`--strategy.place_duration_s` 秒）。
- 到秤重姿勢後 `--strategy.policy_weigh_timeout_s`（20 秒）內沒有完整的一下 → 這次算失敗；整條上限 `--strategy.policy_episode_timeout_s`（90 秒）。
- 空夾爪參考還是用程式做的秤重（開始時、每 10 次），也依高度切，跟錄資料時一樣。
- trials.csv 多一欄 `policy_strokes`：程式看到模型做了幾下（應該是 1）。
- 【未驗證】只用假的模型和手臂測過；模型會不會停在 1 下、往上往下的速度和高度跟錄的差多少，都要上機看。

### 10.1.2 比較 A 和 B1

- 同一組擺設、同樣的盒子，兩個模型各跑一樣多次（建議各 24 次：12 輕、12 重，順序用同一張隨機表）。
- 每次在提示輸入真實重量（`30` 或 `50`），trials.csv 才能算分類正確率。
- 記：夾取成功（trials.csv 的 `pick_ok`）、分類正確（`bin` 對照真實重量）、放置成功（自己看，記在備註）。
- 兩個方法用同一個分類方式（同一個 `classifier_path` 或同一個秤重 session），差別才只在模型。

### 10.2 備案：模型來不及訓練時

夾取和放置可以各自選「模型」或「重播」：`--strategy.pick_source=policy|replay`、`--strategy.place_source=policy|replay`。重播就是把 `weight_sort` 資料集裡某一條示範的動作原樣送出去；秤重、判斷左右、`trials.csv` 都和 §10.1 一樣。重播在同一個程式裡做，follower 不會掉力矩（不能用 `lerobot-replay`，理由同 §8.2）。

| | 夾取 | 放置 | 用的腳本 | 需要 |
|---|---|---|---|---|
| A | 重播 | 重播 | `scripts/hpi_sort_by_weight_scripted.py` | 只要錄好的資料；不用 checkpoint、GPU、相機 |
| B | ACT | 重播 | `scripts/hpi_sort_by_weight.py` | 只用夾取 50 條訓練的 ACT |
| C | GR00T | GR00T 或重播 | `scripts/hpi_sort_by_weight.py` | §9 的完整訓練 |

**選要重播哪一條**：照 §8 的順序錄，episode 編號是夾取 0–49、放左 50–74、放右 75–99（中間有刪掉或重錄就不是，先在 Hugging Face 頁面或 `meta/episodes` 確認）。程式會檢查那一條的指令文字，選錯（例如把放左的編號給夾取）會直接報錯。
- 夾取：A 只有在物品放在**和那一條示範一樣的位置**才夾得到。錄夾取 session 時，前 3 條把物品放在桌上用膠帶標記的位置（仍在 20 × 20 cm 範圍內），A 就從這 3 條裡挑最乾淨的一條；之後部署時物品也放在膠帶上。
- 放置：左右各挑一條動作乾淨、放得準的。放置的起點本來就固定（秤重姿勢），箱子位置也固定，所以重播應該和模型差不多；但箱子裡已經有東西時，重播不會避開，要實測。
- 重播的夾取判定：重播結束時夾爪電流 > 10、而且比開始時高 `lift_min_m`（預設 8 cm）以上才算成功；不會像模型那樣中途提早結束。E033 錄的夾取片段如果抬不到 8 cm，重播時要加 `--strategy.lift_min_m=0.03`。

**A：完全不用模型**
```bash
python scripts/hpi_sort_by_weight_scripted.py \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --strategy.weigh_session_dir=outputs/weigh_routine/<今天的 session> \
  --strategy.heavy_bin=right \
  --strategy.replay_repo_id=<hf 帳號>/weight_sort --strategy.replay_root=~/datasets/weight_sort \
  --strategy.pick_episode=<0–2 之一> --strategy.place_left_episode=<50–74 之一> --strategy.place_right_episode=<75–99 之一>
```
- 啟動前手臂放在休息姿勢；結束（含 Ctrl+C）時會先回到啟動時的位置再放掉力矩
- 只讀 action 欄位，不會下載影片

**B：ACT 只學夾取**

訓練（Brev，用 §9 同一個 image；ACT 不需要 `groot` 套件）。只用夾取的 50 條：
```bash
RUN=act_pick_$(date +%Y%m%d_%H%M%S)
docker run --rm -it --gpus all --shm-size=16g -e HF_TOKEN \
  -v ~/hf_cache:/home/user_lerobot/.cache/huggingface -v ~/outputs:/outputs \
  lerobot-groot-train:$TAG \
  lerobot-train \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --dataset.repo_id=<hf 帳號>/weight_sort --dataset.episodes="[$(seq -s, 0 49)]" \
    --batch_size=8 --steps=30000 --save_freq=5000 \
    --output_dir=/outputs/$RUN --job_name=$RUN
```
- `--batch_size=8`、`--steps=30000` 是 `AGENT_GUIDE.md` §7.3 給 ACT 單一任務約 50 條的起點（30k–80k），不是這個任務驗證過的數字；第一次先用 `--steps=200` 確認能跑
- **【未驗證】** ACT 訓練要多久沒有實測數字；ACT 比 GR00T 小很多，Thor 上直接訓練也可能可行（沒試過）

部署（ACT 不支援 RTC，用預設的同步推論，不要加 `--inference.*`）：
```bash
python scripts/hpi_sort_by_weight.py \
  --strategy.type=weight_sort \
  --strategy.weigh_session_dir=outputs/weigh_routine/<今天的 session> --strategy.heavy_bin=right \
  --strategy.pick_source=policy --strategy.place_source=replay \
  --strategy.replay_repo_id=<hf 帳號>/weight_sort --strategy.replay_root=~/datasets/weight_sort \
  --strategy.place_left_episode=<50–74 之一> --strategy.place_right_episode=<75–99 之一> \
  --policy.path=<ACT checkpoint> \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --robot.cameras="<和錄資料時一模一樣>" \
  --task="Pick up the object" --device=cuda
```
- [ ] **【未驗證】** ACT 接在 `weight_sort` 流程裡（同步推論下的暫停、清空動作佇列）只在測試裡用假的推論引擎跑過，沒有用真的 ACT 跑過
- [ ] **【未驗證】** 重播整段只用假手臂測過；第一次上機先用 A，手放在 Ctrl+C 附近

## 11. 這個 branch 在 Mac 上已驗證的項目（2026-12-01）

環境：conda-forge pinocchio 3.9.0 + casadi 3.7.2，torch 2.15.0（pip），`pip install -e ".[hardware,feetech,viz,dataset,test]"`，macOS arm64。

| 項目 | 結果 |
|---|---|
| 力估計數值和合併前一致 | E032 `weigh_test2` 前 1500 幀，EKF τ_ext 和 TCP wrench：舊程式（`groot-n1.5` + 舊環境）和新程式的最大差異 **0.0** |
| E032 分析重跑 | 5 次夾取、中位數 287 g，和 journal 相同 |
| 秤重腳本 | 假機器人 + 真的 EKF 跑完 empty → baseline ×2 → 物品，輸出和分類正常 |
| 我們新增的模組和改過的 CLI | 36 個模組全部 import 成功 |
| `tests/robots`（含我們的 so_follower 和秤重測試） | 346 passed |
| `tests/processor` | 506 passed |
| `tests/motors` | 115 passed |
| `tests/scripts` | 91 passed |
| record / teleoperate / rollout / 校正檔相關 | 142 passed |
| `tests/teleoperators` | 5 passed |
| `tests/utils` | 254 passed、1 failed：`test_rotation` 要求和 scipy 逐位元相同，conda-forge 的 scipy 差 1e-16（環境差異，合併沒動到這部分）。`test_replay_buffer.py` 在 Mac 的 MPS 上卡住，沒跑完 |
| `tests/cameras` | 32 failed：測試圖片是 Git LFS 指標檔，這台 Mac 沒有 `git lfs pull` |

**沒有驗證**：GR00T N1.7 的載入、訓練、推論（Mac 沒有 CUDA，也沒裝 `groot` extra）；任何實機動作。

## 12. 還沒決定的事

- 每條的實際秒數：§8.1 是估計值，第一條錄完後依實際動作時間調整 `--dataset.episode_time_s`
- 分類用哪兩個重量（2026-12-02 起只有 30 g、50 g）：等 §7.5 的結果決定；分不開的話改用備案的組合
- ~~分類規則改成「兩個參考的中間值門檻」~~：2026-12-02 已實作（`--label heavy_ref`）
