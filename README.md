> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# XAUUSD Price Shock Mining & Early Detection

> **Course:** Data Analysis & Data Mining  
> **Topic:** Mining, classifying shock morphology, and early detection of price shocks (*Price Shock*) on the XAUUSD (M15) time series  
> **Team size:** 4 members | **Status:** Full pipeline completed, validated, LaTeX report, defense slides & interactive demo  
> **Repository:** https://github.com/dohoangminh-vn/xauusd-shock-mining

---

## 1. Overview & Research Questions

The spot gold market (**XAUUSD**) is frequently hit by **price shocks** — extreme price moves over short windows characterized by fat-tailed distributions (`Excess Kurtosis = 56.05`), severe class imbalance (`3.57–4.34%`), strong volatility autocorrelation (`ACF(1) = +0.408`), and concept drift (gold rose `3.46×` between 2021–2026 alone, from `$1,616.70` to `$5,586.02`).

The project implements a 100% reproducible **CRISP-DM** pipeline to answer **3 research questions**:
1. **RQ1 — EDA, statistical testing & shock morphology:** fat-tail behavior, volatility clustering, UTC trading-session asymmetry (`Kruskal–Wallis`, `Chi-square`), causal feature ranking (`Mann–Whitney U` + Cliff's Delta + BH-FDR), and unsupervised shock-morphology clustering (`K-Means`, `Ward HC`, `GMM`).
2. **RQ2 — 5-level progressive modeling roadmap (Level 0 → Level 4):** quantify the real improvement from *Rule Baseline* → *Unsupervised Anomaly* (`Isolation Forest`, `LOF`) → *Interpretable* (`Decision Tree`, `Logistic Regression`) → *Nonlinear + Imbalance Benchmark + Out-of-Sample Platt Calibration + $F_2$ Threshold* (`Random Forest`, `LightGBM`) → *Causal event post-processing with EMA + Schmitt-trigger Hysteresis*.
3. **RQ3 — Concept Drift robustness, explainability & error analysis:** evaluated over 4-fold `Expanding-Window Temporal CV`, `Leave-One-Group-Out Ablation`, `Hard Slice Analysis`, `IF–THEN` rule sets, `TreeSHAP`, and `Error Analysis` zooming in on 4 representative cases on the `Locked Test` set.

### Key output artifacts
- **Q1-standard academic report (LaTeX PDF):** [`docs/report/report.pdf`](docs/report/report.pdf) (source [`docs/report/main.tex`](docs/report/main.tex))
- **Defense presentation slides (Beamer Metropolis PDF):** [`docs/slides/slides.pdf`](docs/slides/slides.pdf) (source [`docs/slides/slides.tex`](docs/slides/slides.tex))
- **Offline interactive demo (open directly in a browser):** [`demo/shock_timeline_demo.html`](demo/shock_timeline_demo.html)
- **3 fully executed notebooks:** [`01_eda_and_stats.ipynb`](notebooks/01_eda_and_stats.ipynb), [`02_unsupervised_mining.ipynb`](notebooks/02_unsupervised_mining.ipynb), [`03_explainability_and_errors.ipynb`](notebooks/03_explainability_and_errors.ipynb)
- **Research log & task assignment:** [`docs/research_log.md`](docs/research_log.md), [`docs/task_assignment.md`](docs/task_assignment.md), [`project_spec.md`](project_spec.md)

---

## 2. Dataset, Ground-Truth Labels & Leak-Free Splitting

- **Kaggle source:** [`novandraanugrah/xauusd-gold-price-historical-data-2004present`](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) (`CC0-1.0`, MetaTrader 4, `XAU_1m_data.csv` with `6,822,714` M1 rows, `,` delimiter, `Europe/Helsinki` timezone cleanly converted to `UTC`, deterministic `M1 → M15` resampling without forward-fill).
- **Xử lý khoảng gián đoạn:** Gắn cờ `is_gap_boundary` cho mọi khoảng trống `>= 45 phút` (`1,324` điểm, bao gồm khoảng đứt dữ liệu **32 ngày / 776.0 giờ** từ `2025-09-12 20:45 UTC` đến `2025-10-15 04:45 UTC`) và loại khỏi cửa sổ nhãn tương lai.
- **Nhãn chống tự chứng minh (*Anti-Tautology*):** Cửa sổ tương lai $[t+1, t+4]$ (`H = 4` nến = 60 phút), `M_{t,4} >= 3.4738 * ATR_14(t)` ($P_{95}$ ước lượng thuần trên `Train`) và hiệu quả định hướng `E_{t,4} >= 0.50`.

| Tập dữ liệu | Khoảng thời gian (UTC) | Số nến M15 | Nến hợp lệ | Sự kiện Shock | Tỷ lệ Shock (%) | Vai trò |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Train`** | `2021-01-03` → `2023-12-31` | 70,792 | 67,667 | 1,438 | 4.339% | Fit ngưỡng nhãn, EDA/Stats, Clustering, Feature Selection, Models |
| **`Validation`** | `2024-01-01` → `2024-12-31` | 23,738 | 22,702 | 470 | 4.132% | `Val-H1`: Fit Platt/Isotonic Calibration; `Val-H2`: Tune $\theta^*$ ($F_2$) & Level 4 |
| **`Test` (Khóa kín)** | `2025-01-01` → `2026-02-27` | 25,099 | 23,951 | 425 | 3.566% | Mở khóa **1 lần duy nhất** với tham số cố định |

---

## 3. Kết quả Thực nghiệm Chính (Sinh tự động từ `results/metrics/`)

### 3.1. Khám phá Hình thái Shock Không giám sát (`Train`, $n=1{,}464$ cơn cực đoan, K-Means $K=3$)
- Lựa chọn khách quan $K = 3$ (`Silhouette = 0.3602`, `Davies–Bouldin = 1.1054`, `Calinski–Harabasz = 598.73`, đồng thuận Ward HC `DB = 1.0782`):
  - **`C_Sharp_Sustained` (`61.61%`):** Bứt phá định hướng gọn (`Eff = 0.903`, `Reversion = 0.029`, `100%` sustained).
  - **`C_Spike_Reversion` (`20.56%`):** Giật râu / đảo chiều mạnh (`Eff = 0.514`, `Reversion = 43.7%`, chứa toàn bộ `24.3%` ca trượt lọc sustained).
  - **`C_Extended_Cascade` (`17.83%`):** Trượt dây chuyền rủi ro đuôi cực đại (`Range = 11.59 ATR`, `Peak = 8.13 ATR`, kéo dài `4.41` nến).

### 3.2. Lộ trình Mô hình Cấp 0 → Cấp 4 (`Expanding-Window CV` & `Locked Test 2025–2026`)
> Mọi số liệu dưới đây trích trực tiếp từ [`cv_expanding_window_summary.csv`](results/metrics/cv_expanding_window_summary.csv) và [`test_final_ladder.csv`](results/metrics/test_final_ladder.csv).

| Cấp | Mô hình / Cấu hình | Expanding-Window CV `PR-AUC` (`Mean ± Std`) ↑ | Test `PR-AUC` ↑ | Test `F2` ↑ | Test `Brier` ↓ | `Event Recall` ↑ | `FA / Week` ↓ | `Lead Time` (phút) ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Statistical Rule Baseline | `0.0597 ± 0.0105` | 0.0383 | 0.1695 | — | **73.65%** | 43.83 | 60.0 |
| 1 | Isolation Forest (Unsup.) | `0.0544 ± 0.0071` | 0.0337 | 0.1453 | — | 71.53% | 39.64 | 60.0 |
| 1 | Local Outlier Factor (Unsup.) | `0.0499 ± 0.0064` | 0.0353 | 0.1418 | — | 68.71% | 36.97 | 60.0 |
| 2 | Decision Tree (Depth 4) | `0.0995 ± 0.0140` | 0.0765 | 0.2424 | 0.1894 | **73.65%** | 16.75 | 60.0 |
| 2 | Logistic Regression | `0.1323 ± 0.0266` | 0.0812 | 0.2208 | 0.1348 | 40.47% | 16.86 | 60.0 |
| 3 | LightGBM (`none + Platt`) | `0.1495 ± 0.0212` | 0.0912 | **0.2482** | 0.0336 | 50.59% | 17.23 | 60.0 |
| 3 | **RF (`cost_sensitive + Platt`)** | **`0.1534 ± 0.0250`** | **0.0983** | 0.2409 | **0.0334** | 38.35% | 9.41 | 60.0 |
| 4 | **RF Champion + EMA/Hysteresis** | **`0.1534 ± 0.0250`** | **0.0983** | 0.2200 | **0.0334** | 36.94% | **3.46** | 60.0 |

### 3.3. Tóm tắt Kiểm chứng Sâu (Bootstrap, Calibration, Ablation, Slice & SHAP)
- **Ý nghĩa thống kê (1,000 Paired Block-Bootstrap, block = 32 nến):** Champion `RF (cost_sensitive + Platt)` vượt trội có ý nghĩa thống kê trên `Test` trước Cấp 0 (`+0.0599`, $p < 0.001$), Cấp 1 IForest (`+0.0646`, $p < 0.001$), Cấp 2 DT (`+0.0218`, $p < 0.001$), Cấp 2 LogReg (`+0.0171`, $p = 0.008$) và Cấp 3 LightGBM (`+0.0070`, $p = 0.040$). Độ ổn định 5 seeds trên `Val`: `0.1381 ± 0.0013`.
- **Hiệu chỉnh xác suất (`Val-H1 → Val-H2`):** Platt Scaling giảm **74.9%** `Brier Score` của `RF (cost_sensitive)` từ `0.15406` → `0.03866` (`ECE`: `0.2934 → 0.0076`), đạt `0.03341` trên `Test`.
- **Hậu xử lý sự kiện Cấp 4 (EMA + Hysteresis):** Cắt giảm **63.3%** `False Alarms / Week` trên `Test` (`9.41 → 3.46`, giảm **92.1%** so với Cấp 0) trong khi bảo toàn **96.3%** `Event Recall` với thời gian cảnh báo sớm trung vị **60 phút**.
- **Ablation & TreeSHAP:** Hai nhóm đóng góp lớn nhất là `temporal_session_context` (`-0.0399` CV PR-AUC khi bỏ) và `volatility_multiscale` (`-0.0188`), hội tụ hoàn toàn với `TreeSHAP` (`hour_sin`, `range_atr_14` $\rho = +0.98$, `atr_14_pct` $\rho = -0.90$, `hour_cos`, `vol_zscore_32` $\rho = +0.94$).
- **Slice Analysis:** Bắt trúng cao nhất ở cụm rủi ro đuôi lớn nhất **`C_Extended_Cascade`** (**`50.0%`** L3 / **`47.1%`** L4), đạt **`72.3%`** Event Recall ở `London_NY_Overlap`, và vượt **`+79.7%`** baseline luật trên lát cắt khó *Onset Slice* (`PR-AUC = 0.1312` vs `0.073`).

---

## 4. Cấu trúc Repository & Phân công 4 Thành viên

| Vai trò | MSSV | Họ và tên | Trụ cột phụ trách | Nhánh Git | Trạng thái |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **TV1** *(Lead)* | `24022399` | **Đỗ Hoàng Minh** | Tiền xử lý (`M1 → M15`, UTC, gap/outage), EDA & Kiểm định thống kê | `feat/tv1-data-eda-stats` | Đã merge `main` |
| **TV2** | `24022261` | **Vũ Thế Anh** | Nhãn Forward-Window Shock, Clustering hình thái & Level 1 Anomaly | `feat/tv2-labeling-unsupervised` | Đã merge `main` |
| **TV3** | `24022363` | **Nguyễn Tiến Ngọc Khánh** | 4 nhóm đặc trưng nhân quả, Chọn lọc Spearman/VIF/MI & Level 0 Rule | `feat/tv3-features-rule-baseline` | Đã merge `main` |
| **TV4** | `24022249` | **Hoàng Tuấn Anh** | Thang mô hình Cấp 2–4, CV, Calibration, Ablation, Slice, SHAP & Error Analysis | `feat/tv4-models-eval-xai` | Đã merge `main` |

```text
xauusd-shock-mining/
├── data/                # raw/ (XAU_1m_data.csv) & processed/ (.gitignore; tải bằng scripts/download_data.py)
├── demo/                # build_demo.py & shock_timeline_demo.html (demo tương tác ngoại tuyến)
├── docs/
│   ├── report/          # Báo cáo Q1 LaTeX (main.tex, references.bib, report.pdf)
│   ├── slides/          # Slide bảo vệ Beamer Metropolis (slides.tex, slides.pdf)
│   ├── research_log.md  # Nhật ký thực nghiệm đầy đủ Ngày 1 -> Ngày 10
│   └── task_assignment.md
├── notebooks/           # 01_eda_and_stats.ipynb, 02_unsupervised_mining.ipynb, 03_explainability_and_errors.ipynb
├── results/
│   ├── metrics/         # Toàn bộ bảng kết quả .csv / .json sinh tự động
│   └── figures/         # 14 biểu đồ vector .pdf (+ .png 300 DPI)
├── scripts/             # download_data.py
├── src/                 # config.py, data_prep.py, eda_stats.py, labeling.py, unsupervised.py,
│                        # features.py, models.py, evaluate.py, run_experiments.py, posthoc_analysis.py
├── tests/               # 19 unit tests (pytest) kiểm chứng toàn vẹn, 0 rò rỉ tương lai & bất biến thang giá
└── requirements.txt
```

---

## 5. Hướng dẫn Tái lập Toàn bộ Dự án (End-to-End Reproducibility)

```bash
git clone https://github.com/dohoangminh-vn/xauusd-shock-mining.git
cd xauusd-shock-mining

python -m venv .venv
.\.venv\Scripts\Activate.ps1       # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Tải dữ liệu Kaggle vào data/raw/
python scripts/download_data.py

# 2. Chạy trọn bộ pipeline tái lập (seed=42)
python -m src.data_prep            # Stage 1 -> data/processed/xauusd_clean.csv (119,629 bars, 11.14 MB)
python -m src.eda_stats            # Stage 1B -> results/metrics/eda_* & figures/eda_*.pdf
python -m src.labeling             # Stage 2A -> data/processed/xauusd_labeled.csv
python -m src.unsupervised         # Stage 2B -> K-Means/Ward/GMM morphology clusters
python -m src.features             # Stage 3 -> data/processed/features.csv (21/23 features selected)
python -m src.run_experiments      # Stage 4 -> 4-fold CV, Calibration, Level 4 & Locked Test
python -m src.posthoc_analysis     # Stage 5 -> Ablation, Slice, DT Rules, TreeSHAP & Error Analysis
python demo/build_demo.py          # Optional -> demo/shock_timeline_demo.html

# 3. Chạy bộ kiểm thử đơn vị (19 tests)
pytest tests/ -v
```


---

**📡 free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
