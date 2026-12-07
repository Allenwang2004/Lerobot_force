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

在 Mac 上改了但還沒 commit 的 `sim/` 程式碼，從 **Mac** 同步過去：

```bash
# 在 Mac 上，於 repo 根目錄執行
rsync -av --exclude __pycache__ sim/ isaac-weightsort:~/Lerobot_force/sim/
```

`generation.json` 記錄的是 `git_commit`（HEAD），**不包含沒 commit 的修改**。
要正式產生訓練資料的話，先 commit、push，再到機器上 `git pull`，這樣 commit 才對得上實際跑的程式碼。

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

一個完整的 session 有 8 段 episode（4 個盒子，每個盒子夾取、放置各一段）。少於 8 段代表有 episode 被丟掉，原因寫在 `generation.json`。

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

### 6.4 多台機器同時收資料（2026-12-07 實測的數字）

目標：例如 100 個 session（每個 session 4 顆盒子、最多 8 段 episode）。

**一台機器同時跑幾個**

| 同時跑 | 每顆盒子 | 總產量（相對 1 個） | 備註 |
| --- | --- | --- | --- |
| 1 個 | 約 1.8 分鐘 | 1 倍 | 啟動約 4.5 分鐘 |
| 2 個 | 約 2.3-2.5 分鐘 | 約 1.5 倍 | **建議用這個** |
| 3 個 | 約 2.9 分鐘 | 約 1.9 倍 | 有一個程式當掉（crash dump，原因不明），啟動拉長到約 12 分鐘 |

RTX 6000 Ada、12 核、70 GB RAM 的機器。一個 session 全部成功時約 4 × 2.4 ≈ 10 分鐘（同時跑 2 個時）；中途失敗的 session 會提早結束，比較短。

**成功率**：最近的測試中，大約一半以上的 session 能 4 顆都放完；其他的在第 3 或第 4 顆失敗。
失敗的那一顆不會存進資料集，同一個 session 前面成功的 episode 會保留，但後面的盒子不會再跑。
所以平均每個 session 少於 8 段，要多跑一些 session。

**新機器的準備時間**：建立機器約 6-7 分鐘；`docker pull` 33.8 GB 加上 `docker build`，實際時間沒量過（第一台花了大約半小時以上）。
第一次啟動 Isaac Sim 會編譯 shader，比較慢；`~/docker/isaaclab3-cache` 只有約 7 MB，可以從已經跑過的機器複製過去：

```bash
# 在 Mac 上，從舊機器拿到 Mac，再傳到新機器
rsync -a isaac-weightsort:~/docker/isaaclab3-cache/ /tmp/isaaclab3-cache/
rsync -a /tmp/isaaclab3-cache/ isaac-weightsort-2:~/docker/isaaclab3-cache/
```

**每台機器的步驟**

1. 照第 3-5 節建立機器、下載 workshop、建立 image、建立 `~/run_gen3.sh`。
2. 程式碼：`git clone` 之後要跟 Mac 上 **同一個 commit**。
   如果 commit 還沒 push 到 GitHub，就用 git bundle 從 Mac 傳過去：

   ```bash
   # 在 Mac 上
   git bundle create /tmp/sim.bundle groot-n1.7-force
   scp /tmp/sim.bundle isaac-weightsort-2:~/
   # 在新機器上
   cd ~/Lerobot_force && git fetch ~/sim.bundle groot-n1.7-force:refs/remotes/mac/groot-n1.7-force
   git checkout --detach mac/groot-n1.7-force
   git log -1 --format=%h     # 要跟 Mac 上的 commit 一樣
   ```

   `generation.json` 的 `git_commit` 是機器上 repo 的 HEAD，用 rsync 同步過去的修改不會反映在裡面。

3. 在 `tmux` 裡同時啟動 2 個，**每個用不同的 seed**，啟動間隔 20 秒以上：

   ```bash
   tmux new -s gen
   # 例：第 k 台機器用 seed 100*k 和 100*k+1（第 1 台 100、101；第 2 台 200、201 ...）
   K=2
   nohup ~/run_gen3.sh --sessions 12 --seed $((100*K))   --max_sessions_failed 1000 > ~/collect_$((100*K)).log   2>&1 &
   sleep 30
   nohup ~/run_gen3.sh --sessions 12 --seed $((100*K+1)) --max_sessions_failed 1000 > ~/collect_$((100*K+1)).log 2>&1 &
   ```

   - **不要加 `--keep_failed`**：正式資料只留成功的 episode。
   - `--max_sessions_failed` 要調大：預設 5，失敗 5 個 session 就整個停掉。
   - 間隔 20 秒以上：輸出資料夾用秒做名稱，同一秒啟動兩個會撞名，第二個直接報錯。
   - `--sessions`：2 小時大約 12 個（同時跑 2 個時）。不要中途用 `docker kill` 停，資料集要正常結束才會寫完整。
   - seed 決定疊放順序和抖動，**所有機器的所有程式都要用不同的 seed**，並記下來。

4. 進度：`grep -E "trial|Wrote" ~/collect_*.log`。每個程式最後一行是 `Wrote ... (N episodes)`。

**合併資料**：每個程式各寫一個資料集（`outputs/sim_weight_sort/<時間戳>/dataset`）。
全部拿回 Mac（第 8 節）之後，用 repo 內的工具合併。這個 repo 用 conda 的 `lerobot` 環境（`uv.toml` 設定 uv 不管理 venv），
所以直接用 conda 環境裡的指令，不要用 `uv run`：

```bash
conda activate lerobot
lerobot-aggregate-datasets \
  --src_repo_ids="[local/ws_a, local/ws_b]" \
  --src_roots="[outputs/sim_weight_sort/<時間戳1>/dataset, outputs/sim_weight_sort/<時間戳2>/dataset]" \
  --dst_repo_id=local/weight_sort_sim_all --dst_root=outputs/sim_weight_sort_all
```

- `src_repo_ids` 和 `src_roots` 的個數要一樣，名稱隨便取但不能重複。`dst_root` 要是還不存在的資料夾。
- 2026-12-07 實測：兩個資料集（23 + 24 段）合併成 47 段、24977 幀，episode 編號重新連續排好，可以用 `LeRobotDataset` 讀。
- 出現 `Could not load libtorchcodec` 的長警告不影響，會自動改用 pyav 解碼。

**模擬裡的簡化（寫在每次的 `generation.json`）**

- `held_box_attached`：盒子從抬起到鬆開是固定在夾爪上的（模擬裡夾爪會把圓形盒身慢慢擠出去）。
  固定之前會用接觸感測器確認兩個夾爪都壓在盒子上（各 > `attach_min_force_n`）。
- `stack_pinned_during_pick`：夾取時疊放處的盒子暫時加重 100 倍，不會被夾爪推動或擠歪。
- 夾住時夾爪讀數約 56-57，真機 E033 約 28-32，兩邊的對應還沒校正。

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
