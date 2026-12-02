# S4E02 講稿草稿 備註（script.draft.json）

**這是草稿，不能直接送 TTS。** 15 個帶 `"_draft_only": true` 的項目（＝全部 `pending` 項）的最上層 `en`／`zh` 只是「字數最多的那一支」（用來算時間），或是指定的代表分支（s9_05、s9_06 放負號那一支），**不是**已選定的結果。`tts_batch_en_vox.py` 只讀 `id`、`seg`、`en`、`say_en`；`make_srt.py` 只讀 `en`、`zh`。草稿直接送進去會唸出 `{{…}}` 字面、無條件唸 optional 項、唸預先挑的那一支。

2026-12-02 草稿；同日依主對話決定修訂兩次（第二輪：10 項待決事項；第三輪：獨立驗收 H1–H7、M1–M10 與小項）。修訂紀錄在文末。

## 定稿檢查（實驗數字出來後產生 `script.json` 時）

1. **選分支**：依 summary.md「判定」節選定每個 pending 項的變體，把該變體的 `en`／`zh`／`say_en` 搬到最上層。`omit` 的變體（s9_06）和條件不成立的 optional 項（s5_09、s7_04、s9_06）整項刪除。s5_08 若選到的 n 等於 100 或 None，交主對話。**例外**：s10_01 不看「判定」節，由主對話看過實驗 C 的 IoU 與深度圖後決定用定稿句或備用句。選定分支後，`visual` 也只留選定分支的畫面描述（s6_06、s7_05、s9_02、s9_05 的 visual 目前同時寫著各分支）。
2. **代入佔位符**：每個佔位符的 `placeholders.<名稱>` 都寫了 `source`、`format`，以及 `en`、`say_en`、`zh` 三個欄位各寫成什麼（附例子）。原則：三個欄位的數值完全一樣，只有寫法不同（例：en「−0.012」、say_en「minus zero point zero one two」、zh「−0.012」；en「12%」、say_en「twelve percent」）。**只要某個佔位符的 say_en 寫法和 en 不同，該項就要補一個 `say_en`**（拿 en 全文、把數字換成唸法；原本已有的 say_en 也要代入）。`src` 若含佔位符也要一併代入。
3. **重新編號**：刪項之後，每段從 01 起重新編號，並更新 `visual`／`placeholders` 裡的交叉引用（例：「見 s7_04」「同 s5_08」「同 s9_05」）。
4. **欄位**：`script.json` **保留** `id`、`seg`、`en`、`zh`、`say_en`（需要時）、`src`、`visual`；**刪除** `pending`、`optional`、`when`、`placeholders`、`variants`、`words_est`、`omit`、`_draft_only`。
5. **最後檢查**：全文（en、zh、say_en、src、visual）不得含 `{{`；不得有上一點要刪的任何欄位；每個 seg 都有項目、id 連續；用 `count_ep02.py` 重數字數（定稿只有一條路徑）。

## (a) 字數與總長

**數法**（主對話確認維持）：每項取 `say_en`（有的話）否則 `en`，用空白切字；`{{佔位符}}` 每個算 3 字；有 `variants` 的項目取最長的變體；`words_est` 覆寫（只有 s7_06 的分步變體用到）。另列 VoxCPM 腳本的算法（套 REPLACE 後用 `[A-Za-z0-9']+` 數，會把小數、千分位、連字號拆成多字）當參考；第 7 段的參考數沒算。重算腳本：`s4/ep02/count_ep02.py`（自 scratchpad 複製到專案內）。

| 段 | 項目數 | 字數（主數法） | 參考：TTS 腳本數法 | 容量（秒 × 2.5） | 判定 |
|---|---|---|---|---|---|
| 1 | 6 | 121 | 123 | 125 | 未超過 |
| 2 | 5 | 121 | 122 | 137.5 | 未超過 |
| 3 | 6 | 148 | 150 | 162.5 | 未超過 |
| 4 | 9 | 220 | 226 | 225 | 未超過 |
| 5 | 9 | 211 | 213 | 212.5 | 未超過 |
| 6 | 6 | 172 | 175 | 175 | 未超過 |
| 7 | 6／5 | 最長路徑 162 | — | 162.5 | 三條路徑都未超過（見下） |
| 8 | 6 | 187 | 191 | 187.5 | 未超過 |
| 9 | 7 | 150 | 153 | 150 | 等於容量 |
| 10 | 3 | 65 | 66 | 62.5 | 超過 2.5（主對話 2026-12-02 決定接受：實際長度以正式旁白為準，第一集實測語速比 2.5 字／秒的估計快，段尾另有 SEG_TAIL 6 秒） |
| **全片（最長路徑）** | **63** | **1557** | | 1600 | |

- **第 7 段的三條路徑**（互斥，涵蓋所有情況）：
  - P1：SPEC 判定門檻第 4 條不成立，且兩個步數的 r_v、r_s 各自同類。s7_01 23＋s7_02 46＋s7_03 23＋s7_04 17＋s7_05 20＋s7_06 最長 27＝**156 字、6 項**。
  - P2：第 4 條不成立，但 r_v 或 r_s 在兩個步數不同類，s7_06 用分步句。23＋46＋23＋17＋20＋33（words_est）＝**162 字、6 項**。
  - P3：第 4 條成立（升級）。23＋46＋23＋s7_05 29＋33＝**154 字、5 項**（s7_04 不講）。
- **第 9 段**取最長組合：s9_05 (a) 31 字、s9_06 (a)＋句尾 19 字。s9_06 最上層依 H7 放負號那一支（18 字），所以最上層不是最長的那支；算字數用的是變體裡的最大值。
- **第 10 段**：s10_01 兩個變體（定稿句 36 字、備用句 34 字）取 36。
- **全片預估長度**（每條路徑都 ≤ 645 秒）：
  - P2（最長）：1557 ÷ 2.5 ＝ 622.8 秒，加停頓 63 × 0.35 ＝ 22.05 秒，合計 **644.8 秒**。
  - P1：1551 字、63 項，合計 642.5 秒。
  - P3：1549 字、62 項，合計 641.3 秒。
- 參考校準：第一集同算法 1600 字、71 項，公式預估 664.9 秒，實錄 612.4 秒（比值 0.92）。本集實錄估計約 595–610 秒（數字密度較高）。
- 每個英文句子（以 . ? ! ; 切開）都 ≤ 35 字，腳本已檢查。

## (b) 佔位符清單（38 個；各自的 source、format、en、say_en、zh 寫在該項的 `placeholders`）

| 佔位符 | 出現在 | 來源（summary.md 為第一出處，CSV 為第二出處） | 格式 |
|---|---|---|---|
| c3_wmax_dist、c3_wmax_gaps | s4_09 | 實驗 C「單條光線」表 box 列；實驗 D 表 δ̄ | 3 位小數（0.000 時寫 less than 0.001／不到 0.001）；1 位 |
| c2_iou_step0、c2_iou_step10000 | s5_06 | 實驗 C 切面表 | 2 位 |
| c4_first_step | s5_07 | 「判定」第 10 條 | 整數、千分位 |
| b_n、b_train_psnr、b_test_psnr、b100_test_psnr | s5_08（b100 也在 s9_02） | 判定 5a；實驗 B 表 | 整數；PSNR 1 位 |
| b_over_n | s5_09 | 判定第 9 條 | 「3 and 5」／zh「3 張和 5」 |
| f_drop、f_change、f_sd_with、f_sd_no | s6_06 | 實驗 F 表、判定第 2 條 | 1 位（f_change 帶號；0.0 時寫 less than 0.1） |
| e2_empty_grad_100、e2_empty_grad_1000 | s7_04（grad_100 也在 s7_05） | 實驗 E2 T = 2^19 表 level=all | 百分比（見下） |
| e2_empty_vertex_5000、e2_empty_grad_5000、e2_empty_vertex_100 | s7_05 | 同上 | 百分比 |
| r_v、r_s | s7_06 | 判定第 7 條、第 15(c) 條 | 2 位 |
| e2_concl_100、e2_concl_5000 | s7_06 分步變體 | 判定第 15(c) 條的各步數 r_v、r_s；英中片語表各 9 句 | 片語 |
| sigma_init_min、sigma_init_max | s7_03 備用句 | 實驗 E「訓練前」那一行 | 2 位 |
| a_hash_wall_s、a_hash_psnr、a_freq_step、a_freq_psnr | s8_02 | 實驗 A「相同訓練時間」那一行（3 seeds 平均） | 整數秒；1 位；整數；1 位 |
| b3_test_psnr | s9_02 | 判定 5b | 1 位 |
| d_expn_abs、d_expn_gaps、d_exp_abs、d_med_abs、d_med_gaps、d_exp、d_expn、d_med | s9_05 | 判定第 6 條、實驗 D 表 | 3 位（d_exp／d_expn／d_med 帶號）；間距倍數 1 位 |

**格式規則**（主對話確認；同一個量全片用同一種位數）：
- 旁白裡所有 PSNR 一律 1 位小數，包括我們實驗的 PSNR 差值與標準差（M10）。論文的 30.056、29.261 旁白說「about 30.1」「about 29.3」，原值只放畫面。
- IoU 2 位、深度偏移 3 位（帶「scene units」）、取樣間距倍數 1 位、比值 2 位、秒數取整數、初始密度 2 位。
- 百分比：同一個量（vertex_frac 一組、grad_frac 一組）在所有用到的步數都 ≥ 10% 時取整數，否則全部取 1 位小數。

## (c) 對大綱的偏離與理由

1. **第 1 段**：hook 句「Can a network learn a 3D scene just from photos of it?」，相機位姿在下一句交代。照片牆畫面加小字「showcase model: 800 × 800 photos · measurements: 400 × 400」。
2. **第 2 段**：σ 的定義用白話「the chance, per unit distance, that a ray stops at that point」，放在「In the paper」之下，是論文 differential probability 的白話、不是引文。
3. **第 3 段 s3_06**：「The photos we measure with are 400 by 400, so 160,000 rays each.」，讓觀眾知道 400 × 400 是量測用的照片。
4. **第 4 段**：心算例子只唸權重與三個結論，像素 (0.75, 0.125, 0) 與白背景只上畫面；stratified sampling 的名稱只在畫面標籤；C3 光線照 `C/rays.json` 實際的名稱 `box`（不寫「正面」）。
5. **第 5 段**：
   - 第 5 點（論文自己的說法）照大綱刪減順序第一步不進旁白，只留 5:03 的畫面引文。
   - 「論文沒有給形式化條件」改成 s5_05 的畫面小字。
   - 第 6 點的 C4 句保留。
6. **第 6 段**：兩個小 MLP 的層數、寬度與 16 個球諧係數只上畫面。hash 的質數說成「one more prime, for z」，與第一集「第一個座標不動、其餘各乘一個大質數」一致（π₁ = 1 不是質數）。
7. **第 7 段**：
   - 第 1 點回顧縮成「Last time's image had no empty space.」並併進第 2 點那一項。
   - 第 3 點 46 字定稿原封不動。
   - s7_05 改用「corners」，沿用 s6_02 的說法，不另外引入 vertices。
   - s7_06 為了 SPEC 第 7 條「兩個比值的結論不同時兩個都講」與實驗 E「早期不成立、後期成立就分階段講」，展開成 9 個同類變體加 1 個分步變體，條件互斥且涵蓋所有情況（H1）。
8. **第 8 段**：
   - 照刪減順序，只報「相同訓練時間」那一組數字，「同樣步數」那句不唸。
   - 「NeRF、NSVF、mip-NeRF 抄自各自論文」只留在畫面角標。
   - 20–60× 的歸因差異改成 s8_05 的畫面小字。
   - 論文數字 31.407、33.176、33.090 不唸；30.056、29.261 唸成 about 30.1、about 29.3，原值只上畫面。
   - mip-NeRF 加半句「another listed method」（facts.md 對 mip-NeRF 只有表上的數字，所以沒有描述它）。
9. **第 9 段**：
   - 卡 1 旁白不唸 COLMAP。
   - 卡 3、4 照 H4 寫清楚主詞與對手（Materials 上 hash 贏 NeRF 的 29.62，只輸 mip-NeRF 與 NSVF）。
   - 「expected depth」第一次出現，加定義句 s9_04。
   - (a) 分支的大綱原句拆成 s9_05＋s9_06 並縮短，句尾用「and it shrinks with denser sampling」。
   - (b) 分支的句尾改成「And the expected-depth offset shrinks as sampling gets denser.」，因為 SPEC 的單調條件測的是 `expn`（H2）。
   - 第 6 點：「pure PyTorch」已在 s8_03 講過，這裡不重複；用「the paper's two-pass sampling」取代觀眾沒聽過的 coarse-to-fine。
10. **第 10 段**：
    - s10_01 保留定稿句，但標 pending，由主對話看過實驗 C 再確認；另寫不帶評價的備用句（M2）。
    - 預告句把「, and」改成「;」。
    - 結尾用完整的「Sources are in the description.」，本段超過容量 2.5 字。
11. **F 不過門檻的分支**：佔位符 `f_change`＝無方向 − 有方向（SPEC 差值的相反數），讓「changed by」的正負號直接對應方向。
12. **合併項目**：相鄰同畫面的短句併成一項（63 項），減少停頓次數。
13. **這一輪為了字數另外刪的**：
    - s2_02 的「in space」；s2_05 改成「at a mid-air point; we only have photos」。
    - s3_05 改成「photo errors」；s3_06 的「the」。
    - s4_03 改成「earlier stretches' leftover fractions」；s4_07 改成「one random point per bin」。
    - s5_02 拿掉句首的「The」。
    - s6_01 改寫成「feeds position … into one large MLP」。
    - s8_01 的「settings」；s8_06 拿掉開頭的「Checking the table:」，第二個比較數字改成「below frequency」。
    - s9_01 改寫；s9_02 數字分支拿掉第二個「dB」與「versus」；s9_04 拿掉「Last,」；s9_05 拿掉「still」；s9_07 拿掉「pure PyTorch」。

## (d) 仍待決定的事項

1. **s4_09 的備用唸法**：w 最大位置差若四捨五入成 0.000，改唸「less than 0.001」（zh「不到 0.001」）。已寫進 placeholders，但還沒收到主對話確認。
2. **總長餘裕**：最長路徑 644.8 秒，離 645 只剩 0.2 秒；之後再加句子都得先刪別處。
3. **等實驗工程師補的**：summary.md「判定」節第 15(c) 條要印出 step 100、1000、5000 三個步數的 r_v、r_s，s7_06 的佔位符已指向那裡。
4. **s7_06 的「per visit」沒有在旁白先交代**：意思是「每次被取樣到時」，畫面右下有「share of visits」。若要補半句，第 7 段已經沒有字數空間。

## (e) 擔心 TTS 唸不好的詞與 say_en

| 詞 | en | say_en | 擔心 |
|---|---|---|---|
| Instant-NGP | Instant-NGP | Instant Ngp | 照第一集 |
| NeRF、mip-NeRF、Mip-NeRF 360 | NeRF … | nerf、mip nerf、mip nerf three sixty | 360 交給 normalizer 會唸成 three hundred sixty |
| NSVF | NSVF | N S V F | 新增（s9_03） |
| V100 | V100 | V one hundred | |
| σ、δ、α | 希臘字母 | sigma、delta、alpha | |
| r(t) = o + td | 式子 | R of T equals O plus T times D | 單獨的大寫字母要唸字母名 |
| T、w（s4_03） | T、w | T、W | 句首單獨的 T；試錄時優先聽 |
| IoU | IoU | I O U | |
| PyTorch（s8_03） | PyTorch | Pie Torch | |
| log-density（s5_03、s6_03、s7_02） | log-density | 沒加 | 依賴連字號；s7_02 加 say_en 會超過定稿的 46 字 |
| 3D、2D | 3D、2D | 有 say_en 的項目寫 three D／two D；其他交給 REPLACE | |
| 10% | 10% | ten percent | |
| 1,000、5,000、10,000、4,096、160,000 | 千分位 | 大多沒加 | 第一集沒有先例；試錄先聽 s3_06、s7_03、s7_05、s8_02 |
| 小數、百分比、負號（佔位符） | 例：−0.012、12% | 例：minus zero point zero one two、twelve percent | 每個佔位符的三種寫法都寫在 placeholders；定稿時要補 say_en（見定稿檢查第 2 點） |
| dB | dB | 沒加 | 照第一集 |

**say_en 自查**：每個 say_en 與 en 的差異只有唸法（縮寫、符號、數字讀法），沒有任何一項的意思或數字不同。驗收員已用 token diff 確認過一次；這一輪改過的 s5_03、s6_01、s7_01、s8_01、s8_04、s9_01、s9_03、s10_01（含備用句）重新比對過。

## 修訂紀錄

**第二輪（主對話對 10 項待決事項的決定）**

| id | 改了什麼 |
|---|---|
| s7_03 | 「uniform fog」的門檻定為 sigma_init_max / sigma_init_min ≤ 1.1，加不帶 uniform 的備用句 |
| s8_02 | visual 把 seed 0 單張的 PSNR 與旁白的 3 seeds 平均分開標示 |
| s5_05、s8_05 | 被刪的兩件事改成畫面小字 |
| s7_06 | 比值改指向 summary.md |
| s9_05 | (b) 遇到 med 與 expn 方向相反時歸 (c) |
| s5_07 | 加「only at the final step」變體 |
| s7_04、s7_05 | 百分比格式 |
| s3_06 | 400 × 400 說明是量測用的照片 |
| s1_01 | 照片牆畫面小字 |
| s10_03 | 結尾改用完整的出處句 |

**第三輪（獨立驗收與主對話決定）**

| id | 改了什麼 |
|---|---|
| s7_06 | H1：v0–v8 的 when 改成「第 4 條不成立且兩個步數同類」，v9（分步）涵蓋其餘所有情況；新的短片語表（英中各 9 句）、words_est 33；「vertices」改「corners」；最上層放 LH |
| s9_06 | H2：(b) 句尾改成「And the expected-depth offset shrinks as sampling gets denser.」；H7：最上層放負號那一支；(a) 句尾改成「with denser sampling」 |
| s9_05 | H3：畫面小字改成「judged on a fixed subset of surface pixels」（依 README T3，像素數取自 D/meta.json）；M1：(a′) 加三 seed 方向一致，(b) 引 SPEC 第 15(b) 條；M8：旁白是全部判定像素的中位數，與單條光線的 ◆▲ 分開標示；主詞改成「expected depth」；(c) 句加「negative meaning closer」 |
| s9_03 | H4：「NeRF renders one image with … Instant-NGP's small MLP loses to mip-NeRF and NSVF on the reflective Materials scene.」 |
| s6_02 | H5：「The hash gets one more prime, for z.」 |
| 全部 pending 項 | H6：placeholders 改成物件，分別寫 source、format、en、say_en、zh；H7：加 `"_draft_only": true` |
| s7_03 | M1：when 改引 SPEC 第 15(a) 條；備用句縮短 |
| s5_09 | M1：when 與 src 補上實作的 final_psnr_sub_mean（README T2） |
| s10_01 | M2：標 pending，加不帶評價的備用句 |
| s7_01、s5_03、s6_01、s4_06 | M3–M7：照驗收建議改寫 |
| s4_09、s3_01、s5_06 | M3–M7：代名詞改成明確的名詞（On this ray, the weight…／The camera's position／we built the scene） |
| s9_04 | M8：visual 標明 ◆ 是這一條光線、最終模型的 expected depth |
| 所有 pending 項 | M9：src 第一個出處指向 summary.md 的對應行 |
| s8_04、s8_06、s6_06 | M10：論文 PSNR 說 about 30.1／29.3，原值只上畫面；F 的差值與標準差 1 位 |
| s7_05 | 小項：「holds … of the corners and gets … of the gradient」 |
| s9_07 | 小項：「the paper's two-pass sampling」 |
| s8_04 | 小項：mip-NeRF 加「another listed method」 |
| s5_08 | 小項：選到的 n 不可等於 100 |
| s4_08、s4_09、s9_04、s9_05 | 小項：C3 光線名稱照 C/rays.json 的 box |
| 多項 | 為了總長 ≤ 645 秒另外刪的字，見 (c) 第 13 點 |

## 定稿紀錄（2026-12-02，產生 `script.json`）

依據：`exp/summary.md`「判定」節（`exp/judgement.json` `complete` = true）＋主對話決定。產生腳本與逐項數字對照放在 scratchpad（build_final.py、final_script_numbers.md），不進專案。`script.json` 63 項：刪 s7_04（optional 不成立），新增 s4_10；第 7 段重新編號（舊 s7_05 → s7_04、舊 s7_06 → s7_05），其他段 id 不變。

**pending 項的選擇**

| id（定稿） | 選了哪個 | 依據 |
|---|---|---|
| s4_09 | 只留距離句；0.003、0.2 | 實驗 C 單條光線表 box 列 −0.0030（取絕對值）；÷ δ̄ 0.01257（實驗 D 表 S128／2048）＝0.24 → 0.2；主對話決定拆句 |
| s4_10（新增） | 「Here's the same ray at steps 0, 100, 1,000 and 10,000.」 | 主對話決定；步數取自 `C/meta.json` `ray_w_steps` = [0, 100, 1000, 10000]，與預定句相同 |
| s5_06 | 第二變體（只報 IoU 與兩個比例）：0.46、74%、33% | 判定第 16 條事後補加表：shell 0.739 < 0.8 → `hollow_wording_ok` = false；主對話決定 |
| s5_07 | 第三變體（不以 Behind 開頭、早於最後一步）：2,500 | `hollow_wording_ok` = false；判定第 10 條 med_abs_med 第一次進入 ±10%：第 2500 步 < 10000；主對話決定 |
| s5_08 | far below 變體：3、44.7、10.4、34.6 | 判定 5a n = 3；第 9 條 n = 3 與 n = 100 差 24.19 dB > 10 →「大幅低於」 |
| s5_09 | 保留（optional 成立）；n 用 3 | 判定第 9 條有 n 符合「先升後降」；「第二句用的 n（符合的最小 n）：3」。草稿 placeholder 寫「所有 n」（3、5、8、12、16），與 summary.md 印的不同，已交主對話確認 |
| s6_06 | 不過門檻變體：−0.6、0.5、1.1 | 判定第 2 條差 0.566 < 門檻 2.154 → 不放畫面；f_change = no_dir − with_dir = −0.566 |
| s7_03 | uniform fog 變體 | 判定第 15(a) 條 1.0002 ≤ 1.1 成立 |
| s7_04（草稿） | 整項刪除 | 判定第 4 條（T = 2^19）0.561／0.239 分落 0.5 兩側 → 升級；optional 條件「第 4 條不成立」不成立 |
| s7_04（定稿，舊 s7_05） | 升級變體：94%、53%、94%、22% | 判定第 4 條成立；E2 T = 2^19 表 level=all：vertex 93.72%（兩步）、grad 52.6%（step 100）、22.4%（step 5000）；兩組都 ≥ 10% → 整數 |
| s7_05（定稿，舊 s7_06） | 分步變體（v9）：step 100 = MM、step 5000 = LL（＋as the paper says） | 判定第 4 條成立 → v9；第 7 條「分階段」：step 100 empty MM、step 5000 LL；主對話決定 |
| s8_02 | 265、35.0、4,600、30.7 | 實驗 A「相同訓練時間」行（264.9 s、35.05→35.0495、約 4627 步→旁白取百位 4,600、30.67）；主對話決定 |
| s9_02 | breaks 變體 | 判定 5b：差 24.19／23.65 dB，兩者都 > 10 |
| s9_05 | (a) 負號變體：0.014、1.1 | 判定第 6 條分支 (a)、expn 平均 −0.01364（D_sign = −1）；÷ δ̄ 0.01257 ＝ 1.09 → 1.1 |
| s9_06 | (a) 負號＋「和取樣間距有關」成立的變體，改措辭 | 判定第 6 條：S = 64／128／256 的 |expn| 0.02408／0.01364／0.00572 單調變小 |
| s10_01 | 定稿句，geometry → surfaces | 主對話決定（不看判定節）：表面深度誤差中位數約 0.008，但實心切面 IoU 只有 0.46 |

**主對話決定（本輪套用）**

1. s10_01：用定稿句，「for the geometry to appear」改「for the surfaces to appear」，zh「幾何就出現了」改「表面就出現了」；src 補實驗 A 深度誤差與實驗 C IoU。
2. s5_06、s5_07：`hollow_wording_ok` = false → 只報數字、不以「Behind」開頭的版本；s5_07 的 src 拿掉第一句用的上界說明，visual 只留第二句的畫面。
3. s4_09 拆句：s4_09 只留距離句；新增 s4_10（見上表）。
4. s8_02：265 s、35.0 dB；freq 30.7 dB、約 4,600 步。
5. s8_04／s8_05／s8_06：勝負字眼改中性比較——s8_04「hash beats NeRF's about 31 in 15 seconds」→「hash at 15 seconds is higher than NeRF's about 31」；s8_05「hash beats 5 minutes of frequency in 5 to 15 seconds」→「comparing hash at 5 to 15 seconds with frequency at 5 minutes」；s8_06「wins 7 of 8 scenes」→「is higher in 7 of 8 scenes」、「wins only 2」→「is higher in 2」（拿掉 only）；zh 同步（「超過」「贏」「只贏」改「高於」「較高」）。
6. 第 7 段：升級路徑，s7_04 刪除，s7_03 uniform fog，結論分階段（見上表）。
7. 第 9 段 (a) 措辭：box 光線在表面前方 > 0.02 的權重約 0.030，其中約 0.025 在前方 > 0.06、從光線前段薄薄散開。s9_06「Weight on the surface's near side pulls the average toward the camera, and it shrinks with denser sampling.」可能被聽成緊貼表面的一小段，改成「A thin spread of weight in front of the surface pulls the average toward the camera, and the offset shrinks with denser sampling.」（zh「表面前方薄薄散開的一些權重…」；「it」改「the offset」避免被聽成權重變少）；s9_05 的 visual 標題字卡同步改成「…by a thin spread of weight in front of the surface」。s9_05 旁白、s4_09 沒有「緊貼表面的尾巴」的暗示，未改。
8. s1_02（驗收員查到的事實錯誤）：NeRF §5.3（p.8–9）的輸入還有 scene bounds，我們的實驗也給了場景範圍框（`exp/nerf.py` `aabb_near_far`，[-1, 1]³）。en 改「We give it 100 photos, each camera's position, direction and focal length, and a box around the scene. No 3D model, no depth.」（刪 nothing else 與 plus），zh 同步；src 補 NeRF p.8–9 §5.3（facts.md §1.3 已收原文）與 nerf.py；visual 的 Known 卡補「scene bounds (a box)」。

**畫面欄順手代入的數字**（visual 原本寫 X／Y／N）：s5_06「74% filled」「33% filled」；s5_08 `n3_`；s5_09「3 photos: best at step 500」；s5_07「第 2,500 步」；s7_03 E1「93.5% of the others are empty」（判定第 8 條 T = 2^19）。

**字數**（count_ep02.py 的數法改讀 `script.json`、第 7 段改成一般加總）：1 段 124、2 段 121、3 段 148、4 段 226、5 段 215、6 段 173、7 段 145、8 段 192、9 段 149、10 段 65；全片 1558 字、63 項，公式估 645.2 秒。第 4、5、8、10 段超過容量（4：+1；5：+2.5；8：+4.5；10：+2.5 已接受）。增加主要來自 say_en 把數字拼成字（例：0.003 → 5 字）、新增 s4_10、s8 中性措辭、s1_02 補 scene bounds。實際長度以正式旁白為準。

### 主對話追加（定稿後）
- s7_05 改寫（原片語表 MM／LL 句讀起來彆扭、zh 連用兩次「一樣」）：en「At step 100, empty space gets about its share of the gradient, per corner and per visit; by step 5,000 it gets far less on both counts, as the paper says.」；結論仍分階段（step 100 MM、step 5,000 LL），數字不變。
- 待決點拍板：s5_09 只報 n = 3（照 summary）；s5_06 旁白不加 precision，畫面補一行 precision 0.997；s8_02 用 35.0（由 35.0495 取一位）；超出容量 0.2 秒不刪字，以實錄為準。
- 用詞：第 7 段旁白與畫面統一用 corner（承接 s6_02 的 cube 8 corners），README 用詞表已註記。
- s5_09 改寫（第 5 段驗收 H）：B 的曲線每 500 步評估一次、第一個評估點就是最高點，「rises」那一段沒有量到 → 「For 3 photos, the test score is highest at our first check, step 500, then falls.」
- 用詞統一：en／say_en 的「sample gap(s)」→「sampling gap(s)」（第 9 段驗收；README 用詞表）。
- 定稿驗收（17:xx）後主對話修改：s9_06「shrinks when we train with denser sampling」（評估取樣越密偏移反而變大，單調只對訓練 S 成立）；s9_03「loses to」→「scores below」（中性措辭，與 s8 一致）；s9_05「1.1 training sampling gaps」＋「sits almost exactly on the surface」（|offset| < 0.001）；zh：s5_09「之後下降」、s7_05「兩種算的方式」；visual：s5_06 補 precision 99.7%、s7_04 補 visits 數字。
- 字數：全片約 1572 字、公式估約 650 秒，比 645 秒多約 5 秒（< 1%）；依「長度跟著旁白」原則接受，不刪字，以實錄為準。
