# 在 Brev 上跑 Isaac Sim 產生模擬資料

這份是 `sim/scripts/generate_demos.py` 在 Brev 上的完整操作流程，從開機器到把資料拿回 Mac。
內容依照 2026-12-07 實際在用的機器 `isaac-weightsort` 整理。標了 **【未驗證】** 的步驟沒有實際跑過。

整體架構：

```
Mac (brev CLI)
  └─ Brev 機器 (RTX GPU, Ubuntu, 使用者 shadeform)
       ├─ ~/Lerobot_force                       本 repo（掛進容器 /work/Lerobot）
       ├─ ~/sim2real/Sim-to-Real-SO-101-Workshop 場景、機器人 USD（掛進容器 /work/s2r，唯讀）
       ├─ ~/docker/isaaclab3-cache               Isaac Sim 快取（掛進容器 /root/.cache）
       └─ docker image weightsort-isaaclab3      = nvcr.io/nvidia/isaac-lab:3.0.0 + LeRobot 資料集寫入需要的套件
```

程式碼和輸出都在主機的資料夾裡，容器每次跑完就刪掉（`--rm`）。

## 1. Mac 端準備

```bash
brew install brevdev/homebrew-brev/brev   # 已裝過就跳過；brev --version 確認
brev login                                # 開瀏覽器登入
brev ls orgs                              # 確認目前的 org
```

`brev login` 之後，brev 會自動把每台機器的 SSH 設定寫進 `~/.brev/ssh_config`，並在 `~/.ssh/config` 加上 `Include`。
所以機器開好之後，`ssh <機器名稱>`、`rsync`、`scp` 都可以直接用機器名稱。

## 2. 選機器

### 2.1 GPU 的限制

- Isaac Sim 需要有 RT core 的 RTX GPU。**A100、H100 不能用**（沒有 RT core）。
- workshop 測過的有 RTX 6000 Pro、RTX 5090、RTX 6000 Ada。目前用的是 **RTX 6000 Ada**（48 GB）。
- 程式用 **Isaac Lab 3.0**。原因是 Isaac Sim 5.1（Isaac Lab 2.3）的 RTX renderer，在 580 以後的驅動上會當掉。
  Brev 機器的驅動通常很新（`isaac-weightsort` 是 595.91），所以不要用 workshop README 裡的 2.3 容器。
- 硬碟：兩個 image 加起來約 68 GB（`isaac-lab:3.0.0` 33.8 GB、`weightsort-isaaclab3` 34 GB），再加上資料集。至少要 150 GB。

### 2.2 查有哪些機型

```bash
brev search gpu --wide | grep -i -E "TYPE|rtx|l40|a6000"
```

要看的欄位：

| 欄位 | 意思 |
| --- | --- |
| `TYPE` | 建立機器時 `--type` 要填的名稱 |
| `$/HR` | 每小時價格 |
| `DISK` | 硬碟大小 |
| `FEATURES` | `S` = 可以停機（stop 後硬碟保留，停機期間不收 GPU 費用）。`-` = **不能停機，只能刪除** |

2026-12-07 查到的幾個選項（價格會變，以 `brev search` 為準）：

| TYPE | GPU | $/HR | DISK | 可停機 | 備註 |
| --- | --- | --- | --- | --- | --- |
| `massedcompute_RTX6000Ada` | RTX 6000 Ada 48 GB | $0.89 | 350 GB | 否 | 目前在用，確定能跑 |
| `excesssupply_RTX5090` | RTX 5090 32 GB | $0.78 | 900 GB | 否 | workshop 測過；本專案【未驗證】 |
| `massedcompute_L40S` | L40S 48 GB | $1.18 | 625 GB | 否 | 有 RT core；本專案【未驗證】 |
| `g6.xlarge` (aws) | L4 24 GB | $0.97 | 可調 | 是 | 有 RT core，可停機；本專案【未驗證】 |

`massedcompute_*` **不能停機**：不用的時候只能刪除，刪除後硬碟上的東西全部消失。
所以刪除之前一定要先把資料拿回來（見第 8 節）。

## 3. 建立機器

```bash
# 先看會開哪一種，不會真的建立
brev create isaac-weightsort --type massedcompute_RTX6000Ada --dry-run

# 建立（預設等最多 300 秒讓機器就緒）
brev create isaac-weightsort --type massedcompute_RTX6000Ada

# 可以給多個 type，第一個沒貨就自動試下一個
brev create isaac-weightsort --type massedcompute_RTX6000Ada,excesssupply_RTX5090
```

建立需要幾分鐘（`BOOT` 欄位大約 6-7 分鐘）。用 `brev ls` 看狀態，等到 `STATUS RUNNING`、`BUILD COMPLETED`、`SHELL READY`：

```
 NAME              STATUS   BUILD      SHELL  ID         MACHINE                   GPU
 isaac-weightsort  RUNNING  COMPLETED  READY  lbm8cys0j  massedcompute_RTX6000Ada  RTX6000Ada
```

也可以在網頁 <https://brev.nvidia.com> 建立，結果一樣。

## 4. 連線

```bash
brev shell isaac-weightsort          # 開一個 SSH shell
ssh isaac-weightsort                 # 一樣，用一般的 ssh（brev 已寫好設定）
brev open isaac-weightsort cursor    # 用 Cursor / VS Code 遠端打開（code、cursor、tmux 都可以）
brev exec isaac-weightsort "nvidia-smi"   # 不進去，直接跑一個指令
```

如果 `ssh isaac-weightsort` 連不到（例如機器重建過），先跑 `brev refresh` 更新 SSH 設定。

機器上的使用者是 `shadeform`，家目錄 `/home/shadeform`。它在 `docker` 和 `sudo` 群組裡。

## 5. 機器上的第一次設定

以下都在 Brev 機器上執行（`ssh isaac-weightsort` 進去之後）。

### 5.1 確認 GPU 和硬碟

```bash
nvidia-smi                  # 要看到 RTX GPU，記下驅動版本
df -h ~                     # 剩餘空間至少 150 GB
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi   # 容器看得到 GPU【未驗證這個 tag】
```

### 5.2 下載 workshop（場景和機器人模型）

USD 檔在 Git LFS 裡，一定要 `git lfs pull`，不然載入的會是 LFS 指標檔，場景會是空的。

```bash
git lfs install
mkdir -p ~/sim2real && cd ~/sim2real
git clone https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop.git
cd Sim-to-Real-SO-101-Workshop && git lfs pull
ls source/sim_to_real_so101/assets/usd     # 要有 SO-ARM101-USD.usd、lightbox-simple.usd、mat.usda
git log --oneline -1                        # 記下 commit；目前用的是 ce807d9
```

### 5.3 下載本 repo

```bash
cd ~
git clone https://github.com/Allenwang2004/Lerobot_force.git
cd Lerobot_force && git checkout groot-n1.7-force
```

`generation.json` 記錄的是機器上 repo 的 `git_commit`（HEAD），**不包含沒 commit 的修改**。
所以正式收資料時，程式一律在 Mac 上 commit、push，機器上照 6.4 的 B 更新到同一個 commit。
（除錯時可以從 Mac 用 `rsync -av --exclude __pycache__ sim/ <機器>:~/Lerobot_force/sim/` 直接傳，但這樣收的資料不能用來訓練。）

### 5.4 建立 Docker image

Isaac Lab 3.0 的官方 image 沒有 LeRobot 資料集寫入器需要的套件，所以在它上面加一層。
torch、numpy、pandas、pyarrow 固定在 Isaac Lab 原本附的版本，避免把 Isaac Lab 弄壞。

```bash
docker pull nvcr.io/nvidia/isaac-lab:3.0.0
# 如果要求登入：docker login nvcr.io，帳號填 $oauthtoken，密碼填 NGC API key【未驗證是否需要】

mkdir -p ~/weightsort_image
cat > ~/weightsort_image/Dockerfile <<'EOF'
# Isaac Lab 3.0 + the packages this repo's LeRobot dataset writer imports. torch / numpy / pandas /
# pyarrow stay at the versions Isaac Lab ships with.
FROM nvcr.io/nvidia/isaac-lab:3.0.0
USER root
RUN /opt/isaaclab-venv/bin/python -c "import numpy, torch, torchvision, pandas, pyarrow; print(f\"numpy=={numpy.__version__}\ntorch=={torch.__version__}\ntorchvision=={torchvision.__version__}\npandas=={pandas.__version__}\npyarrow=={pyarrow.__version__}\")" > /tmp/constraints.txt \
 && cat /tmp/constraints.txt \
 && (command -v uv >/dev/null && uv pip install --python /opt/isaaclab-venv/bin/python -c /tmp/constraints.txt \
      "datasets>=4.8.0,<6.0.0" "av>=15.0.0,<16.0.0" "jsonlines>=4.0.0,<5.0.0" "draccus>=0.11.6,<0.12.0" \
      "deepdiff>=7.0.1,<9.0.0" "huggingface-hub>=1.31.0,<3.0.0" \
    || /opt/isaaclab-venv/bin/python -m pip install -c /tmp/constraints.txt \
      "datasets>=4.8.0,<6.0.0" "av>=15.0.0,<16.0.0" "jsonlines>=4.0.0,<5.0.0" "draccus>=0.11.6,<0.12.0" \
      "deepdiff>=7.0.1,<9.0.0" "huggingface-hub>=1.31.0,<3.0.0")
EOF

docker build -t weightsort-isaaclab3 ~/weightsort_image 2>&1 | tee ~/build.log
```

LeRobot 本身不用 `pip install`：`generate_demos.py` 會自己把 repo 的 `src/` 和 `sim/` 加到 `sys.path`。

### 5.5 執行腳本

```bash
cat > ~/run_gen3.sh <<'EOF'
#!/bin/bash
# Usage: run_gen3.sh <args for generate_demos.py>   (Isaac Lab 3.0 image with LeRobot deps)
mkdir -p ~/docker/isaaclab3-cache
sudo docker run --rm --gpus all --network=host --user root -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v ~/docker/isaaclab3-cache:/root/.cache:rw \
  -v ~/sim2real/Sim-to-Real-SO-101-Workshop:/work/s2r:ro \
  -v ~/Lerobot_force:/work/Lerobot \
  --entrypoint /workspace/isaaclab/isaaclab.sh weightsort-isaaclab3 \
  -p /work/Lerobot/sim/scripts/generate_demos.py --workshop_dir /work/s2r \
  --out_dir /work/Lerobot/outputs/sim_weight_sort "$@"
EOF
chmod +x ~/run_gen3.sh
```

各個掛載的用途：

| 主機 | 容器 | 用途 |
| --- | --- | --- |
| `~/Lerobot_force` | `/work/Lerobot` | 程式碼；輸出寫到 `outputs/sim_weight_sort/` |
| `~/sim2real/Sim-to-Real-SO-101-Workshop` | `/work/s2r`（唯讀） | 機器人、燈箱、桌墊的 USD |
| `~/docker/isaaclab3-cache` | `/root/.cache` | Isaac Sim 的 shader 等快取，讓之後啟動比較快 |

`run_gen3.sh` 後面接的參數會直接傳給 `generate_demos.py`。參數說明見 `generate_demos.py --help`，或看該檔案開頭。

## 6. 執行

長時間的執行一定要在 `tmux` 裡跑，SSH 斷線才不會中斷：

```bash
tmux new -s gen          # 斷線後用 tmux attach -t gen 回來
```

### 6.1 第一步：只檢查場景

只把盒子疊好、停在休息姿勢，每個相機存一張圖。不錄資料。

```bash
~/run_gen3.sh --check_scene 2>&1 | tee ~/check.log
```

### 6.2 第二步：短跑一個 session

```bash
~/run_gen3.sh --sessions 1 --seed 0 2>&1 | tee ~/gen_s1_seed0.log
```

跑完最後一行會是：

```
INFO generate_demos: Wrote /work/Lerobot/outputs/sim_weight_sort/<時間戳> (N episodes)
```

一個完整的 session 有 4 段 episode：每顆盒子一段「整段」（指令 `Sort the object by weight`），內容是夾取、移到秤重姿勢、秤重（照實機 E033 的流程：靜止 2 秒，上下 3 次各 10 cm，共 14.5 秒）、放置。少於 4 段代表有盒子失敗，原因寫在 `generation.json`。
每一段的起訖幀記在 `generation.json` 的 `segments`，8.1 用它切出分段版本（夾取、放置各自一段，跟實機的分段格式一樣）。
（2026-12-07 以前的 run 是分段格式：每顆盒子夾取、放置各一段，秤重沒有錄。）

### 6.3 正式產生

確認第 7 節的檢查都沒問題之後再跑：

```bash
~/run_gen3.sh --sessions 50 --seed 0 2>&1 | tee ~/gen_s50_seed0.log
```

- 每次執行都寫到新的 `outputs/sim_weight_sort/<YYYYmmdd_HHMMSS>/`，不會覆蓋舊的。
- 失敗的 session 累積到 `--max_sessions_failed`（預設 5）就停止。正式收的時候要調大，見 6.4。
- 分好幾次跑的話，每次都要換 `--seed`，不然會產生一樣的疊放順序。用了哪些 seed 要記下來。
- 除錯用的參數：`--max_trials 1`（每個 session 只做一個盒子）、`--first_trial 2`（前面的盒子直接擺進放置區，從第 3 顆開始）、`--log_segments`（每段動作後記錄盒子和關節）。
  `--keep_failed` 會連失敗的 episode 也存下來，**這種資料不能拿去訓練**。

### 6.4 多台機器同時收資料（照這節做）

每台機器都照下面 A-E 做。第 k 台機器（k = 1, 2, 3, ...，`isaac-weightsort` 是第 1 台）用 seed `100k` 和 `100k+1`。
**所有機器、所有程式的 seed 都不能重複**，重複的 seed 會產生一模一樣的資料。用了哪幾台、哪些 seed，記下來。

**A. 開機器、第一次設定**（每台一次）

1. 第 3 節建立機器，名稱例如 `isaac-weightsort-2`。等 `brev ls` 顯示 `RUNNING / COMPLETED / READY`。
2. `ssh isaac-weightsort-2` 進去，照第 5 節做完 5.1-5.5：檢查 GPU、下載 workshop（要 `git lfs pull`）、clone 本 repo、`docker pull` + `docker build`、建立 `~/run_gen3.sh`。
   `docker pull` 33.8 GB 加 `docker build`，要等一段時間。
3. （可省略，啟動會快一點）把第 1 台的 Isaac Sim 快取複製過去，在 **Mac** 上：

   ```bash
   rsync -a isaac-weightsort:~/docker/isaaclab3-cache/ /tmp/isaaclab3-cache/
   rsync -a /tmp/isaaclab3-cache/ isaac-weightsort-2:~/docker/isaaclab3-cache/
   ```

**B. 程式更新到最新的 commit**（每次收之前都做）

程式只從 GitHub 拿，不要用 rsync 傳，這樣 `generation.json` 裡的 `git_commit` 才對得上實際跑的程式。

```bash
cd ~/Lerobot_force
git fetch origin
git checkout groot-n1.7-force
git reset --hard origin/groot-n1.7-force   # 丟掉機器上任何本地修改（例如之前 rsync 過去的）
git status --short | grep -v outputs       # 要沒有任何輸出
git log -1 --format='%h %s'                # 每台機器都要是同一個 commit；跟 Mac 上 `git log -1` 對一下
```

**C. 開始收**（在 `tmux` 裡做，SSH 斷線不會中斷）

```bash
tmux new -s gen            # 斷線後用 tmux attach -t gen 回來
K=2                        # 第幾台機器
SESSIONS=12                # 每個程式幾個 session；同時跑 2 個時，12 個約 2 小時
for S in $((100*K)) $((100*K+1)); do
  nohup ~/run_gen3.sh --sessions $SESSIONS --seed $S --max_sessions_failed 1000 > ~/collect_$S.log 2>&1 &
  sleep 30
done
```

- 一台機器同時跑 **2 個**。3 個比較快一點，但有當掉過一次，而且啟動變很慢。
- **不要加** `--keep_failed`（會把失敗的 episode 也存起來，不能拿去訓練）和 `--log_segments`（只是除錯用）。
- `--max_sessions_failed 1000`：預設 5，失敗 5 個 session 就整個停掉；正式收不要讓它停。
- 兩個程式啟動要間隔 20 秒以上：輸出資料夾用秒命名，同一秒啟動會撞名。
- 中途不要 `docker kill`：資料集要正常結束才會寫完整。要少收一點，下次把 `SESSIONS` 設小。

**D. 看進度、確認跑完**

```bash
grep -E "session .* (ok|failed)|Wrote|Traceback" ~/collect_*.log | tail -20
sudo docker ps            # 沒有任何容器 = 都跑完了
```

每個程式最後一行是 `Wrote /work/Lerobot/outputs/sim_weight_sort/<時間戳> (N episodes)`。有 `Traceback` 的話，把那個 log 拿回來看。

**Isaac Sim 偶爾會當掉**：log 裡有 `[crash] Crash detected` 而且沒有 `Wrote`，就是那個程式當掉了
（2026-12-07 遇過兩次，都在啟動後幾分鐘內；原因不明，GPU 沒有錯誤）。它的輸出資料夾裡沒有 `generation.json`，資料不能用。
處理：用**同一個 seed** 再跑一次（換一個新的 log 檔名），那個沒有 `generation.json` 的資料夾不用管，合併時會自動跳過（8.1）。

**E. 把資料拿回 Mac，然後刪機器**

在 **Mac** 上（影片只有 root 能讀，所以要 `--rsync-path="sudo rsync"`）：

```bash
M=isaac-weightsort-2
rsync -av --rsync-path="sudo rsync" $M:~/Lerobot_force/outputs/sim_weight_sort/ outputs/sim_weight_sort/
mkdir -p outputs/sim_weight_sort/logs_$M && rsync -av "$M:~/collect_*.log" outputs/sim_weight_sort/logs_$M/
ls -la outputs/sim_weight_sort/*/dataset/videos/*/chunk-000/   # 每個資料夾 front、wrist 各一個 mp4
```

確認資料都在 Mac 上之後才刪機器（第 9 節）。`massedcompute_*` 不能停機，只能刪，刪了硬碟內容就沒了。

**實測數字**（2026-12-07，RTX 6000 Ada、12 核）

| 同時跑 | 每顆盒子 | 總產量（相對 1 個） | 備註 |
| --- | --- | --- | --- |
| 1 個 | 約 1.8 分鐘 | 1 倍 | 啟動約 4.5 分鐘 |
| 2 個 | 約 2.3-2.5 分鐘 | 約 1.5 倍 | 建議 |
| 3 個 | 約 2.9 分鐘 | 約 1.9 倍 | 有一個當掉，啟動拉長到約 12 分鐘 |

一個 4 顆都成功的 session 約 10 分鐘。失敗的那一顆不存，該 session 後面的盒子也不跑，所以平均每個 session 少於 8 段。

**模擬裡的簡化（每次都寫在 `generation.json`）**

- `held_box_attached`：盒子先靠夾爪真的夾起來；抬起後確認盒子還在兩爪之間、兩爪的接觸力都超過 `attach_min_force_n`（5 N），才固定在夾爪上直到鬆開。沒通過就算夾取失敗。
- `stack_pinned_during_pick`：夾取時疊放處的盒子暫時加重 100 倍，不會被夾爪推動。
- 夾爪讀數和真機還沒校正：模擬夾住時約 46-49，真機 E033 約 28-32。

## 7. 檢查結果

```bash
RUN=~/Lerobot_force/outputs/sim_weight_sort/$(ls ~/Lerobot_force/outputs/sim_weight_sort | tail -1)
ls $RUN                       # assets/  dataset/  generation.json
ls $RUN/dataset/videos/       # observation.images.front/  observation.images.wrist/
python3 -m json.tool $RUN/generation.json | less
```

`generation.json` 裡要看的：
- `seed`、`git_commit`、`args`：這次執行用的設定
- `episodes`：每段 episode 的結果，被丟掉的會寫原因
- `jaw_holding_real`：每次夾取後夾爪的讀數。真機 E033 夾住盒子時大約 28-32；模擬目前約 56-57，夾爪讀數的對應還沒校正

`sim/README.md` 的「Check before generating many sessions」列了其他要檢查的項目（桌面高度、秤重姿勢跟左邊盒堆會不會撞、墊高台大小、相機位置）。

## 8. 把資料拿回 Mac

容器是用 root 跑的，所以輸出檔案的擁有者是 root，而且影片檔（`*.mp4`）只有 root 能讀。
一般的 `rsync` 會漏掉影片（`Permission denied`），要加 `--rsync-path="sudo rsync"`，讓機器那一端用 sudo 讀。

在 **Mac** 上執行：

```bash
# 整個輸出資料夾（rsync 可以續傳，只傳新的）
rsync -av --rsync-path="sudo rsync" isaac-weightsort:~/Lerobot_force/outputs/sim_weight_sort/ outputs/sim_weight_sort/

# 或只拿一次執行
rsync -av --rsync-path="sudo rsync" isaac-weightsort:~/Lerobot_force/outputs/sim_weight_sort/<時間戳> outputs/sim_weight_sort/

# 確認影片有拿到（每支程式 front、wrist 各一個 file-000.mp4，約 100 MB 和 40 MB）
ls -la outputs/sim_weight_sort/<時間戳>/dataset/videos/*/chunk-000/

# 打開影片（front 和 wrist 都看）
open outputs/sim_weight_sort/<時間戳>/dataset/videos/observation.images.front/chunk-000/*.mp4
open outputs/sim_weight_sort/<時間戳>/dataset/videos/observation.images.wrist/chunk-000/*.mp4
```

### 8.1 合併所有資料，上傳到 Hugging Face

全部機器的資料都拿回 Mac 之後（6.4 的 E），在 **Mac** 上做。這個 repo 用 conda 的 `lerobot` 環境（`uv.toml` 設定 uv 不管理 venv），
所以下面都在 `conda activate lerobot` 之後執行，不要用 `uv run`。

**1. 登入 Hugging Face**（一次就好）

到 <https://huggingface.co/settings/tokens> 建一個 **Write** token，然後：

```bash
conda activate lerobot
hf auth login            # 貼上 token
hf auth whoami           # 確認帳號
```

**2. 只留完整的輪次**

一輪（session）4 顆盒子都夾起、放好才算完整。不完整的輪次缺的是後面（下層）的盒子，留著會讓上層的資料比下層多，
所以每個 run 先過濾，只留完整輪次的 episode：

```bash
python sim/scripts/keep_complete_sessions.py outputs/sim_weight_sort/2*/
```

- 每個 run 會多一個 `dataset_complete/`（過濾後的資料集）和 `dataset_complete.json`（留了哪幾輪、刪了哪些 episode）。原本的 `dataset/` 不會被改。
- 當掉的 run（沒有 `generation.json`）會被跳過；一個完整輪次都沒有的 run 不會寫出 `dataset_complete/`。
- 已經有 `dataset_complete/` 的 run 會報錯、不會覆蓋。要重做，先刪掉那個 run 的 `dataset_complete/` 和 `dataset_complete.json`。
- 2026-12-07 用舊的分段格式實測：seed 100 的 run 有 3 輪、15 段，只有第 1 輪完整，過濾後剩 8 段，可以用 `LeRobotDataset` 讀。整段格式每個完整輪次是 4 段。

**3. 切出分段版本**

把每條整段 episode 切成「夾取」（開始到抬起）和「放置」（秤完、從秤重姿勢開始到結束）兩段，移到秤重姿勢和秤重那段不放進來。
這跟實機的分段格式一樣（實機的放置 session 也是從秤重姿勢開始），兩邊可以合併：

```bash
python sim/scripts/split_full_episodes.py outputs/sim_weight_sort/2*/
```

- 每個 run 會多一個 `dataset_split/` 和 `dataset_split.json`（每段來自哪條整段、哪個範圍）。`dataset_complete/` 不會被改。
- 影片要解碼再重新編碼，比較花時間。
- 已經有 `dataset_split/` 的 run 會報錯、不會覆蓋；沒有 `dataset_complete/` 的 run 會被跳過。

**4. 合併成兩個資料集：整段、分段**

每個 run 各有一個整段（`dataset_complete`）和一個分段（`dataset_split`）資料集，訓練只讀一個，所以各自合併。
`HF_USER` 換成你的帳號；`DST` 必須是還不存在的資料夾。

```bash
HF_USER=<你的 hf 帳號>
DAY=$(date +%Y%m%d)
for KIND in complete split; do
  NAME=$([ $KIND = complete ] && echo weight_sort_sim_full || echo weight_sort_sim)
  # 只取有這個資料夾的 run（正常結束、而且至少有一個完整輪次）
  ROOTS=$(for d in outputs/sim_weight_sort/2*/; do [ -d "$d/dataset_$KIND" ] && echo "${d%/}/dataset_$KIND"; done | paste -sd, -)
  IDS=$(for d in outputs/sim_weight_sort/2*/; do [ -d "$d/dataset_$KIND" ] && echo "local/run_$(basename "$d")_$KIND"; done | paste -sd, -)
  echo "$NAME: 合併 $(echo $ROOTS | tr , '\n' | wc -l) 個資料集"
  lerobot-aggregate-datasets \
    --src_repo_ids="[$IDS]" --src_roots="[$ROOTS]" \
    --dst_repo_id=$HF_USER/$NAME --dst_root=outputs/${NAME}_$DAY
done
```

- 結果在 `outputs/weight_sort_sim_full_<日期>`（整段）和 `outputs/weight_sort_sim_<日期>`（分段）。
- 只有一個 run 時不用合併（工具至少要兩個），下一步直接用那個 run 的 `dataset_complete` 和 `dataset_split`。
- 出現 `Could not load libtorchcodec` 的長警告不影響，會自動改用 pyav。
- 合併時出現 `non monotonically increasing dts` 然後失敗：有些 run 的影片時間基準不同（2026-12-08 遇到：3 個 run 的 `dataset_complete` 在 Mac 上重新編碼過，是 1/15360，其他是 1/90000）。
  先檢查，再把不同的那幾個檔案只改時間基準、不重新編碼（畫面和時間都不變），刪掉沒合併完的輸出資料夾後重跑：

  ```bash
  python -c "
  import av, glob
  for f in sorted(glob.glob('outputs/sim_weight_sort/2*/dataset_complete/videos/*/*/*.mp4')):
      with av.open(f) as c: print(c.streams.video[0].time_base, f)" | sort | uniq -c -w 8
  # 對每個 1/15360 的檔案 F：
  ffmpeg -v error -i "$F" -c copy -video_track_timescale 90000 -movflags +faststart "$F.tmp.mp4" && mv "$F.tmp.mp4" "$F"
  ```
- 2026-12-07 實測：兩個資料集（23 + 24 段）合併成 47 段、24977 幀，可以用 `LeRobotDataset` 讀。

**5. 確認合併結果**（兩個資料集都做，`DST` 換成上面的資料夾）

```bash
DST=outputs/weight_sort_sim_full_$DAY     # 分段的換成 outputs/weight_sort_sim_$DAY
python -c "
import json; i = json.load(open('$DST/meta/info.json'))
print('episodes', i['total_episodes'], 'frames', i['total_frames'], 'fps', i['fps'])
print(list(i['features']))"
```

- 整段：episode 數要等於所有 `dataset_complete.json` 的 `episodes_kept` 加起來，而且是 4 的倍數（每個完整輪次 4 段）。
- 分段：episode 數是整段的 2 倍。

**6. 上傳（私人資料集）**（兩個資料集各上傳一次）

用 LeRobot 自己的上傳，它會一起建立 LeRobot 讀資料集需要的版本 tag（`hf upload` 不會）：

```bash
NAME=weight_sort_sim_full                  # 分段的換成 weight_sort_sim
python - <<PY
from lerobot.datasets import LeRobotDataset
ds = LeRobotDataset("$HF_USER/$NAME", root="outputs/${NAME}_$DAY")
print(ds.meta.total_episodes, "episodes")
ds.push_to_hub(private=True, upload_large_folder=True)
PY
```

- 上傳完到 `https://huggingface.co/datasets/<你的 hf 帳號>/weight_sort_sim_full`（和 `weight_sort_sim`）確認是 **Private**、episode 數正確。
- 在別的機器（例如 Brev 訓練機）讀的時候用 `--dataset.repo_id=<你的 hf 帳號>/weight_sort_sim`，要有能讀私人資料集的 token。
- 每次合併上傳用了哪些 run（時間戳）、哪些 seed、哪個 commit，記下來。

2026-12-08 實際跑過：79 個完整輪次 → `coconut19/weight_sort_sim_full`（316 條整段）和 `coconut19/weight_sort_sim`（632 條分段），都是私人。

**實機資料不要跟模擬資料合併**：實機錄的 `observation.state` 是 124 維（還有電流、負載等）加上 `observation.hpi`，
模擬只有 6 維，欄位不同，合併工具會拒絕。實機資料另外上傳成自己的資料集（`docs/project/THOR_TODO.md` §8）。
兩者要一起訓練的話，要先決定怎麼對齊欄位。

## 9. 收尾：停機或刪除

**機器開著就一直計費**，不管有沒有在跑模擬。

```bash
brev ls                         # 確認有哪些機器在跑
brev stop isaac-weightsort      # 只有 FEATURES 有 S 的機型可以停；硬碟保留，之後 brev start 繼續用
brev delete isaac-weightsort    # 不能停機的機型（例如 massedcompute_*）只能刪除；硬碟內容全部消失，不能復原
```

刪除前確認：
- [ ] `outputs/sim_weight_sort/` 全部複製回 Mac 了
- [ ] 在機器上改過的程式碼已經 commit/push，或同步回 Mac 了
- [ ] 需要的 log 都複製回來了（`~/*.log`）

刪掉之後要再用，就從第 3 節重新開始。`docker pull` 和 `docker build` 要再做一次，image 大約 34 GB，要花一些時間。

## 10. 常見狀況

| 狀況 | 原因和處理 |
| --- | --- |
| 開到 A100 / H100 | 沒有 RT core，Isaac Sim 不能算圖。刪掉，換 RTX 機型 |
| 用 Isaac Lab 2.3（workshop README 的容器）一啟動 renderer 就當掉 | 驅動 > 580 時 Isaac Sim 5.1 的已知問題。用本文件的 3.0 image |
| 場景裡沒有機器人或燈箱 | workshop 沒做 `git lfs pull` |
| `ModuleNotFoundError`（datasets、av 等） | 用到官方 image 而不是 `weightsort-isaaclab3`，或 image 沒 build 成功（看 `~/build.log`） |
| log 裡有 `isaaclab.sh is deprecated`、`AppLauncher is deprecated` | Isaac Lab 3.0 的警告，目前不影響執行 |
| log 裡有 `'torchcodec' is not available ... falling back to 'pyav'` | 不影響，只是解碼器換成 pyav |
| `ssh isaac-weightsort` 連不上 | `brev refresh`；再不行看 `brev ls` 機器是不是還在 |
