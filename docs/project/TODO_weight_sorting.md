# TODO：依重量分類的夾取放置任務 — A 階段（程式秤重，不用模型）

建立日期：2026-11-30　｜　手臂：`orange_robot`（SO-101，Jetson Thor）　｜　依據：`EXPERIMENT_JOURNAL.md` E032

## 整體目標

```
① GR00T：「Pick up the object」        → 偵測到夾住並抬起
② 程式控制的秤重動作（本文件 A 階段）    → 和基準物品比較：較重 / 較輕
③ GR00T：「Place the object in the left bin」（較重）或「... right bin」（較輕）
```

**A 階段只做 ②**：確認「固定的秤重動作 + 估計的力」能不能穩定分出輕重。這一步不需要模型；能分出來之後，才進入 B 階段（錄示範資料、微調 GR00T）。

## 從 E032 知道的限制（設計依據）

- **靜止時量不到重量**：齒輪撐住大部分重力，電流不會變。一定要在移動中量。
- **重量被高估、而且跟方向有關**：123.5 g 往上抬讀到約 4.6 倍，往下放約 0 倍。**不要算絕對重量，要和基準物品比較。**
- **同一物品重複量測差約 ±20%**（222–325 g）。E032 的動作是人手遙控、每次不同，用程式控制固定動作後應該會改善，要實測。
- **判斷「夾住」很可靠**：`gripper.current_raw` > 10 就是夾住（閒置 0–5，夾住 18–28）。
- 閘門設定：秤重時用 `use_static_gate=False`。

---

## A1. 獨立的秤重腳本（先不接 teleoperate）

檔案：`scripts/hpi_weigh_routine.py`（入口）＋ `src/lerobot/robots/so_follower/dynamics/weigh_routine.py`（之後流程控制腳本也會用到）。**程式已完成、單元測試和假機器人跑過，還沒上機（2026-12-01）**。只連 follower，不連 leader，以避免「程式接管手臂」和「遙控」互相衝突。

- [x] 連線 follower，掛上估計器 pipeline（`make_so_torque_pipeline_steps`，`estimation_method="ekf"`、`use_static_gate=False`）
- [x] 啟動時檢查 EKF 真的有在跑（沒有退回 LPF），否則中止
- [ ] **定義秤重動作**：從固定的「秤重起點」姿勢開始，在關節空間做固定的上下來回
  - [x] 決定動哪幾個關節（候選：shoulder_lift + elbow_flex 一起動，讓夾爪尖端大致垂直移動 10–15 cm）→ 只動這兩個關節，用 IK 算出正上方 `--stroke_height_m`（預設 0.10 m）的終點
  - [x] 速度固定（例如一趟約 1.5 秒）；來回次數 N（先試 3 次）
  - [x] 每一趟的開頭丟掉 0.25 秒（加速度、齒輪間隙）；上下兩端各停 0.5 秒
  - [x] 不能超出關節範圍（檢查 URDF 限制）；設定 `max_relative_target` 限制每步的移動量（預設 10°）
- [x] **空手參考**：夾爪閉合、沒夾東西，做一次同樣的動作，記下往上／往下的 fz 平均
- [x] **量測物品**：用指令讓夾爪夾住（手動把物品放進夾爪），確認夾爪電流 > 10，再做同樣的動作
- [x] 輸出：Δfz_up、Δfz_down、兩者平均、每一趟的數值（看一致性）
- [ ] **決定分類用哪個特徵**：只用往上（訊號大）、上下平均，或兩個都記錄，由 A3 的結果決定
  - 兩種都記錄：`fz`，以及 `fz_slef`（只用 shoulder_lift + elbow_flex 的 τ_ext 換算的垂直力）。E032 離線比較：往上抬時 `fz_slef` 兩次錄影只差 7%（fz 差 26%），樣本只有 8 次夾取、單一重量。分類預設用 `delta_fz_slef_up`（`--classify_feature` 可改）
- [x] 存檔：每次量測存一份 CSV（時間、關節、電流、fz），並追加一行到彙總表

## A2. 基準與判斷

- [x] 「設定基準」模式：用基準物品量 5 次，存平均值和標準差 → 改成 `--label baseline` 的量測都寫進同一個 session 的 `summary.csv`，判斷時從那裡算平均和標準差
- [x] 「判斷」模式：量一次，比基準大 → `HEAVIER`，小 → `LIGHTER`；差距在雜訊範圍內 → `UNSURE`
  - [x] 門檻：先用「基準 ± 2 個標準差」，A3 之後再調整
- [x] 印出判斷結果和信心（距離門檻幾個標準差）

## A3. 驗證實驗（記錄成 E033）

**2026-12-02 修改：手邊只有 30 g 和 50 g 兩個重量。** 原本的 0／50／123.5／250／500 g 計畫改成下面這樣。
兩者只差 20 g，比 E032 看到的雜訊還小（同一個 123.5 g 物品 5 次估計差約 ±50 g；肩關節電流 1 LSB ≈ TCP 上 45 g），
**很可能分不出來**。所以 A3 先當「可行性測試」：量清楚雜訊，再決定這兩個重量能不能拿來做分類。

- [ ] 量測的物品：空夾爪（`empty`）、30 g、50 g。用料理秤確認實際重量，寫進 `--true_mass_g`
- [ ] 兩個重量放進**外觀一樣**的容器（B 階段模型只能靠指令分左右，不能從外觀學捷徑）；容器的重量也要算進去
- [ ] 每個重量量 **10 次**（原本 5 次；差距小，需要多一點次數才估得準標準差），**順序打亂**（E028 發熱）
- [ ] 選做、不用另外買東西就能多一個點：30 g + 50 g 放進同一個容器（約 80 g）量 5 次，用來看 Δfz 和重量是不是線性
- [ ] 每次量測記下時間；能的話記馬達溫度
- [ ] 分析：
  - [ ] 每個重量的平均和標準差（`delta_fz_slef_up`、`delta_fz_up` 都看）
  - [ ] 30 g 和 50 g 的分布有沒有重疊；中間值當門檻時各自的正確率
  - [ ] 30 g 和空夾爪分不分得開（比 30 vs 50 容易，作為下限參考）
  - [ ] 依標準差推算：要分辨到 95% 正確，兩個重量至少要差多少
- [ ] 和 E032（人手遙控的動作）比較：固定動作有沒有比較穩定
- [ ] 把 E033 寫進 `EXPERIMENT_JOURNAL.md`，資料和圖放進 `experiments/e033/`

**A 階段通過的條件**（建議，開始前確認）：30 g 和 50 g 各 10 次，用兩者平均的中間值當門檻，**各自至少 9／10 正確**，而且分布不重疊。

**沒通過時的備案**（依序考慮）：
1. 增加秤重動作的次數或行程（`--n_strokes`、`--stroke_height_m`），平均更多次來降低雜訊，再量一次
2. 換成差距較大的組合：例如「空容器 vs 50 g」或「30 g vs 80 g（兩個一起）」，任務仍然是分輕重
3. 任務改成「有沒有東西」：空容器 vs 有放東西的容器（E032 已證明這個做得到）

**分類規則：兩個參考、中間值門檻（2026-12-02 已實作）**：秤重 session 裡 30 g 用 `--label baseline`（輕的參考）、50 g 用 `--label heavy_ref`（重的參考），各 ≥ 2 次。兩者都有時，物品用兩者平均的中間值分成 HEAVIER／LIGHTER，**不會有 UNSURE**，也只秤一次（`classify_two_references`，`weigh_routine.py`；`weight_sort.py` 和 `hpi_weigh_routine.py` 都會用）。沒有 `heavy_ref` 時維持舊的單一基準規則。

## A4. 接上 teleoperate（A1–A3 通過後再做）

- [ ] 在 teleoperate 裡加一個按鍵：按下去 → 暫停遙控 → 執行秤重動作 → 印出結果 → 恢復遙控
- [ ] **要處理的問題**：秤重結束時 follower 和 leader 的位置不一樣，恢復遙控時 follower 會突然跳到 leader 的位置
  - [x] 方案 1：秤重結束後回到秤重起點，並等 leader 對齊（顯示兩者差距）才恢復 → 2026-12-01 寫成 `lerobot-record --episode_start_pose_file`（錄放置示範用，見 THOR_TODO §8.2）和 `src/lerobot/robots/so_follower/leader_alignment.py`；teleoperate 的按鍵還沒做，目前不需要
  - [ ] 方案 2：恢復時用內插，慢慢移到 leader 的位置
- [ ] 秤重結果送到 Rerun（新增一個文字或數值欄位）

## 安全注意

- [ ] 秤重動作的範圍不能碰到桌面和周圍的東西；第一次先空跑、慢速
- [ ] 夾爪不要長時間大力夾著（E025：夾爪馬達 id=6 曾經過載），量完就鬆開
- [ ] 隨時能用 Ctrl+C 停止，停止時馬達維持力矩、不要讓手臂掉下來

## B 階段預告（A 通過之後）

- 錄示範資料：「Pick up the object」、「Place the object in the left bin」、「Place the object in the right bin」（一次一個物品；夾取 50、左 25、右 25，見 THOR_TODO §8）
- 微調 GR00T N1.7（branch `groot-n1.7-force`）
- [x] 流程控制程式：把 ① GR00T 夾取 → ② 秤重 → ③ GR00T 放置 串起來 → 2026-12-01 寫成 `scripts/hpi_sort_by_weight.py`（`--strategy.type=weight_sort`，`src/lerobot/rollout/strategies/weight_sort.py`），只用假模型、假手臂測過（THOR_TODO §10.1）
- 之後可以比較：V4（力放在 state 裡）端到端學習分類，對照「程式秤重 + 換指令」

## C. 輕重分類器（2026-12-08 決定）

N1.7 學整段動作（夾取 → 程式秤重 → 放置），**輕重由獨立的分類器判斷**，結果寫進觀測的兩個欄位
`weighed`、`is_heavy`（秤完前 0/0，輕 1/0，重 1/1；只加在實機資料，模擬不加）。
**B1（整段版 + 這兩個欄位）只用實機資料訓練**（2026-12-08 決定）；模擬資料只用在 A（分段版）。
N1.7 只看當下一幀
（`n_obs_steps = 1`），自己判斷輕重不可靠，所以分開做。

**依據（E033，30 g / 50 g 各 3 次，樣本很少）**：第一下往上的 `delta_fz_slef_up` 平均已分得開
（30 g 0.69–0.81、50 g 0.97–1.03 N，不重疊），但逐幀只有 25/45 幀分得開 → 分類器要看一整段、取平均。

- [ ] 資料：新的實機整段錄製每條都存力矩欄位、各段起訖幀、真實重量（照隨機表），收資料時就有分類器的標籤（程式已寫，`REAL_DATA_COLLECTION.md` §4）
- [ ] 特徵：每一下往上／往下的 `fz`、`fz_slef` 平均（扣掉當次 session 的空夾爪參考）；另外試「只用夾取抬起那一段」
- [ ] 模型：先用簡單的（例如邏輯迴歸），**一定要和現有的中間值門檻 `classify_two_references` 比**，沒比較好就用門檻
- [ ] 驗證：依日期／session 分開做交叉驗證，不要隨機拆（同一天的資料很像，會高估正確率）
- [ ] 執行時接到流程控制：秤重完 → 分類器 → 填 `weighed`、`is_heavy`
- [x] 程式碼（2026-12-08，只用假資料測過）：錄製 `lerobot-record --weight_sort.*`（`robots/so_follower/weight_sort_episode.py`）；
  轉資料集 `scripts/hpi_weight_sort_dataset.py`；分類器 `robots/so_follower/weight_classifier.py` + `scripts/hpi_train_weight_classifier.py`；
  部署 `--strategy.episode_format=full --strategy.classifier_path=...`（THOR_TODO §10.1.1）
