# ep02 影片說明草稿（收尾時整理成英文說明＋繁中）

> 隨做隨寫：各段製作中發現「要放進說明」的項目都記在這裡。定稿前要再對 PDF／facts.md 核對一次。

## 論文（完整書目）
- NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis — Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng. ECCV 2020 (oral). arXiv:2003.08934 (v2)
- Instant Neural Graphics Primitives with a Multiresolution Hash Encoding — Müller, Evans, Schied, Keller. ACM Trans. Graph. 41(4), Article 102 (SIGGRAPH 2022). arXiv:2201.05989 (v2)
- Next episode: Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields — Barron, Mildenhall, Verbin, Srinivasan, Hedman. arXiv:2111.12077 (2021)（專案內沒有 PDF，只對過 facts.md 第 443 行）
- mip-NeRF (Barron et al. 2021) 與 NSVF (Liu et al. 2020)：數值取自 Instant-NGP Table 2（p.10，"values taken from the respective papers"）
- COLMAP（Schönberger & Frahm, CVPR 2016）：NeRF 真實場景的相機位姿來源（NeRF 參考文獻 [39]）
- 第 9 段畫面提到的 NV、SRN、LLFF（「25 photos still beat NV, SRN, LLFF given 100」取自 NeRF p.13 §6.4 與 Table 2）；書目照 NeRF 參考文獻原文：
  - NV：Lombardi, Simon, Saragih, Schwartz, Lehrmann, Sheikh. Neural Volumes: Learning Dynamic Renderable Volumes from Images. ACM Transactions on Graphics (SIGGRAPH) 2019（NeRF [24]）
  - SRN：Sitzmann, Zollhoefer, Wetzstein. Scene Representation Networks: Continuous 3D-Structure-Aware Neural Scene Representations. NeurIPS 2019（NeRF [42]）
  - LLFF：Mildenhall, Srinivasan, Ortiz-Cayon, Kalantari, Ramamoorthi, Ng, Kar. Local Light Field Fusion: Practical View Synthesis with Prescriptive Sampling Guidelines. ACM Transactions on Graphics (SIGGRAPH) 2019（NeRF [28]）

## 程式碼與授權
- 本片沒有使用官方程式碼：github.com/bmild/nerf（MIT License）、github.com/NVlabs/instant-ngp（NVIDIA Source Code License，非商用）
- 所有實驗用我們自己寫的純 PyTorch 程式；論文圖表全部重畫

## 畫面標籤的意思
- Our experiment：我們自己的程式與場景跑出來的結果
- Computed：本頻道依論文或實驗數字推算
- Our reading：我們對論文說法的解讀
- Paper／Redrawn from：論文原文或重畫自論文

## 實驗設定（要寫進說明）
- 場景：自建合成場景（Blinn-Phong 著色；這是我們實驗的著色設定，不是引用的論文）；訓練 100 張、測試 25 張；量測用 400 × 400，展示模型用 800 × 800
- 場景範圍框 aabb = [-1, 1]³（exp/nerf.py:338）
- **Optimizer（畫面只寫「Adam · lr 1e-2 / 5e-4」，完整設定放這裡；nerf.py:605-619）**
  - hash（T = 2^19、2^15）：一個 Adam、三個 param group；lr 1e-2 固定；betas (0.9, 0.99)；eps 1e-15；L2 weight decay 1e-6 只加在兩個 MLP 的 2-D 權重矩陣（PyTorch Adam 的 weight_decay，非 AdamW）；hash table 與 bias 不加
  - frequency encoding（8 × 256 MLP）：Adam；lr 5e-4 固定；betas (0.9, 0.999)；eps 1e-8；無 weight decay
  - 兩者都沒有學習率衰減、沒有 coarse/fine 取樣、沒有 occupancy grid → 我們的時間不能和論文比
- 每個方法 3 個 seed；結果是平均（± 樣本標準差）
- 偏離事前規格的地方（exp/README.md:89-160 逐條列出）：D 的評估改在 200,000 個表面像素子集上；B 的逐步曲線每 500 步、8 張視角子集；D 的 S = 128 兩組沿用 A 第 5000 步 checkpoint
- 「輪廓帶／內部」切分（SPEC 第 16 條）是看過 IoU 結果後才加的描述性指標
- A 部分 run 的程式版本紀錄有誤（exp/README.md 末段）：只影響來源紀錄，數字已由 CSV 獨立重算一致

## 更正
- 第一集結尾說「a handful of photos」，實際用 100 張（第 1 段已更正）
