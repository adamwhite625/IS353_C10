> ## Bản nộp Cuối kỳ — Nhóm 09 (Đề tài C.10)
>
> - **Bản nộp chính thức ngày 29/11/2026 (`submission_midterm2/`, giữ nguyên nguyên trạng đã nộp):** [BAO_CAO_CUOI_KY.pdf](submission_midterm2/BAO_CAO_CUOI_KY.pdf) · [BAO_CAO_CUOI_KY.docx](submission_midterm2/BAO_CAO_CUOI_KY.docx) · [SNA_G09_C10_Cuoi_Ky.pdf](submission_midterm2/SNA_G09_C10_Cuoi_Ky.pdf) · [SNA_G09_C10_Cuoi_Ky.pptx](submission_midterm2/SNA_G09_C10_Cuoi_Ky.pptx) · [Gói nén Midterm2.zip](submission_midterm2/SNA-Group09-C10-Graph-Midterm2.zip)
> - **Báo cáo Markdown (có ghi nhận đính chính hậu kiểm 30/12/2026):** [BAO_CAO_CUOI_KY.md](docs/BAO_CAO_CUOI_KY.md) · [Nguồn số liệu slide](docs/slides_cuoi_ky/NOTES.md)
> - **Phụ lục hỏi–đáp phản biện:** [PHU_LUC_HOI_DAP_PHAN_BIEN.md](docs/PHU_LUC_HOI_DAP_PHAN_BIEN.md) · **Nhật ký giao thức & tra cứu 5 commit:** [CHANGELOG_PROTOCOL.md](docs/CHANGELOG_PROTOCOL.md)
> - **Bảng đính chính hậu kiểm (30/12/2026, tính từ CSV gốc không chạy lại lưới 5×5):** [Saliency cân bằng 5 GNN](results/analysis/main/post_submission_saliency_balanced.csv) · [Wilcoxon + Holm 10 cặp Drop@5](results/analysis/main/post_submission_wilcoxon_holm_drop5.csv)
> - **Phạm vi cuối kỳ (trả lời FB-1..FB-4):** GCN 2 lớp · 2 tập dữ liệu (BA-Shapes 140 nút test, Cora 100 nút test) · lưới 5 seed GNN × 5 seed explainer (Saliency, GNNExplainer `size_loss=sum`, PGExplainer 3-hop) + 2 baseline (Random, Nearest-First) · đánh giá $\kappa@k$, Fidelity Drop/Inv, Motif AUROC/AP (CI 95% bootstrap, Wilcoxon–Holm), Error Analysis (T1–T5) và D1 Seed-Ensemble.
> - **Cách tái lập số liệu cuối kỳ:** xem mục **[Kết quả cuối kỳ và cách chạy lại](#kết-quả-cuối-kỳ-và-cách-chạy-lại-pn2-pn3)** và **[Quy trình cuối kỳ của PN1](#quy-trình-cuối-kỳ-của-pn1)** ở cuối trang.
>
> *(Các mục 1–4 bên dưới là tư liệu lịch sử từ giai đoạn Giữa kỳ T01–T09 và đề cương ban đầu; GAT và các dataset mở rộng không nằm trong phạm vi thực nghiệm cuối kỳ theo FB-4. Các bản `.docx`/`.pptx` cũ trong `docs/` là bản dựng trước ngày nộp 29/11.)*

### Tóm tắt kết quả chính Cuối kỳ ($k = 5$, trung bình 5 GNN × 5 seed explainer)

| Dataset | Phương pháp | Drop@5 [CI 95%] | Inv@5 [CI 95%] | Motif AUROC [CI 95%] |
|---|---|---:|---:|---:|
| **BA-Shapes** (140 nút; AUROC 71 nút) | Nearest-First | **0,291** [0,232; 0,353] | 0,091 [0,062; 0,124] | 0,668 [0,649; 0,689] |
| | GNNExplainer (`sum`) | 0,270 [0,219; 0,326] | **0,058** [0,022; 0,102] | 0,631 [0,580; 0,683] |
| | Saliency | 0,248 [0,198; 0,298] | 0,059 [0,031; 0,087] | 0,527 [0,456; 0,598] |
| | PGExplainer (3-hop) | 0,185 [0,141; 0,228] | 0,265 [0,217; 0,317] | **0,731** [0,652; 0,808] |
| | Random | 0,156 [0,121; 0,192] | 0,293 [0,252; 0,340] | 0,500 [0,500; 0,500] |
| **Cora** (100 nút) | GNNExplainer (`sum`) | **0,080** [0,055; 0,106] | **−0,129** [−0,152; −0,106] | – |
| | Saliency | 0,074 [0,040; 0,108] | −0,079 [−0,098; −0,061] | – |
| | Nearest-First | 0,039 [0,005; 0,074] | −0,078 [−0,096; −0,061] | – |
| | PGExplainer (3-hop) | 0,009 [−0,012; 0,031] | 0,022 [−0,003; 0,048] | – |
| | Random | 0,003 [−0,015; 0,024] | 0,022 [−0,002; 0,047] | – |

*(Nguồn: `results/analysis/main/main_by_method_budget.csv`; bảng đính chính Saliency cân bằng 5 GNN cho Bảng 5.2/A.3 và Wilcoxon–Holm 10 cặp Drop@5 nằm tại `results/analysis/main/post_submission_*.csv`.)*

---

> **Bổ sung T03/T06/T09 (Giữa kỳ, lịch sử) — Đức + Kha:** thực hiện trong [notebook đánh giá](notebooks/05_duc_kha_evaluation/01_baseline_evaluation.ipynb), gồm kiểm tra đầu vào, hai baseline Random/Nearest-first, fidelity, ground-truth metrics và agreement. Kết quả đầy đủ nằm trong [results/](notebooks/05_duc_kha_evaluation/results/).
>
> **[BẢNG SỐ LIỆU MIDTERM T06 — ĐỨC + KHA](docs/BANG_SO_LIEU_MIDTERM_T06_DUC_KHA.md)** tổng hợp fidelity, AUROC, Average Precision, Jaccard, Kendall tau-b, runtime baseline, nhận xét và giới hạn. Đánh giá trên 40 node validation, ngân sách k = 1, 3, 5, 10 và 5 repeat baseline; thu được 2.080 dòng metrics, 6.080 dòng agreement, không ghi nhận lỗi. Báo cáo trình bày mean, SD mẫu và số node hợp lệ; giữ NaN cho metric không xác định. Các bảng T05 bên dưới được giữ làm kết quả lịch sử; sử dụng bảng T06 cho giao thức đánh giá mới. Phần bổ sung không gồm slide.


# GNN Explainability Benchmark & Analysis (SNA - UIT 2026)

## Nhóm 09 - Đề tài C.10: Making Graph Machine Learning Models Explainable



**Giảng viên hướng dẫn:** TS. Trần Hưng Nghiệp (`nghiepth@uit.edu.vn`)  

**Nhóm sinh viên thực hiện (Nhóm 09):**

- **Nguyễn Trường Vũ** (23521812) - Nhóm trưởng / Điều phối chung (Phân nhóm 1: T01, T04, T07)

- **Nguyễn Lê Bảo Đăng** (23520230) - Phụ trách Phân nhóm 1 (T01: Chuẩn bị Dữ liệu & Mô hình GNN)

- **Nguyễn Hải Thiện** (23521481) - Phụ trách Phân nhóm 2 (T02, T05, T08: Thuật toán PGExplainer)

- **Nguyễn Trọng Khôi** (23520783) - Phụ trách Phân nhóm 2 (T02, T05, T08: Thuật toán Saliency & GNNExplainer)

- **Vòng Việt Đức** (23520324) - Phụ trách Phân nhóm 3 (T03, T06, T09: Độ đo Đánh giá Fidelity & Agreement)

- **Nguyễn Hoàng Kha** (23520667) - Phụ trách Phân nhóm 3 (T04, T07, T09: Phương pháp Baseline & Phân tích Đồ thị)



---



## 1. Lộ trình Nghiên cứu Tổng thể (8 Tuần & 8 Thí nghiệm)



Đồ án được thiết kế theo 3 giai đoạn nghiên cứu bám sát đề cương và yêu cầu học thuật của TS. Trần Hưng Nghiệp:



| Giai đoạn | Thời gian | Nhiệm vụ & Mục tiêu cốt lõi | Output chính |
| :--- | :--- | :--- | :--- |
| **Giai đoạn 1: Prototype Giữa kỳ** | 16/10 - 21/10 | Xây dựng pipeline cơ sở (T01-T09): Fix GCN BA-Shapes (93.57%), 3 Explainers (GNNExplainer, PGExplainer, Saliency), 2 Baselines (Random, Nearest-First), Fidelity, Agreement. | Báo cáo & Slide Giữa kỳ, Demo Notebooks, `edge_scores.csv`. |
| **Giai đoạn 2: Khảo sát Toàn diện** | Tuần 2 - Tuần 7 | Thực hiện **Exp 1 đến Exp 8**: Huấn luyện GCN/GAT 5 seeds, Sanity check motif, đường cong Fidelity theo ngân sách, ma trận Agreement, phân rã phương sai (seed GNN vs seed explainer), mở rộng đồ thị thực tế (Amazon Photo, ogbn-arxiv,...). | Bảng số liệu benchmark toàn diện. |
| **Giai đoạn 3: Báo cáo Cuối kỳ** | Tuần 7 - Tuần 8 | Đánh giá test set cho các phát hiện đã khóa (FB-1..FB-4), thử nghiệm D1 Seed-Ensemble, hoàn thiện Báo cáo kỹ thuật, Slide và Repository tái lập. | Technical Report, Slide, Repository (`submission_midterm2/`). |

---



## 2. Kiến trúc Phần mềm (Modular Monolith Architecture)



Repository được tổ chức theo chuẩn **Clean Architecture / Modular Monolith**, giúp mã nguồn có tính mở rộng cao, không bị rối rắm khi thêm nhiều task hay dataset mới:



```text
repo/
├── .gitignore                          # Cấu hình GitHub (loại bỏ *.pt nặng, cache, temp logs)
├── pyproject.toml                      # Cho phép cài đặt package `pip install -e .`
├── requirements.txt                    # Danh sách thư viện phụ thuộc
├── README.md                           # Tài liệu tổng thể này
│
├── src/                                # CORE LIBRARY: Package `sna`
│   └── sna/
│       ├── core/                       # Cấu hình hệ thống, đường dẫn, Typed Dataclasses
│       │   ├── config.py
│       │   └── types.py                # CandidateEdgesResult, ExplainerResult, MetricResult
│       │
│       ├── data/                       # [Data Module] Nạp đồ thị, chia split, candidate edges
│       │   ├── loader.py               # load_dataset('bashapes' / 'cora')
│       │   └── candidate_edges.py      # Trích xuất 2-hop graph (BG05, BG07)
│       │
│       ├── models/                     # [Models Module] Kiến trúc GNN & Checkpoints
│       │   ├── gcn.py                  # GCN 2 lớp
│       │   ├── gat.py                  # GAT 2 lớp (cho Exp 1, Exp 5)
│       │   └── checkpoint.py           # Quản lý checkpoint và khóa model.eval() (CPU/CUDA)
│       │
│       ├── explainers/                 # [Explainers Module] Thuật toán giải thích (BG04, BG06)
│       │   ├── base.py                 # Abstract BaseExplainer interface
│       │   ├── saliency.py             # Saliency Gradient (Khôi)
│       │   ├── gnnexplainer.py         # GNNExplainer (Khôi)
│       │   ├── pgexplainer.py          # PGExplainer (Thiện)
│       │   ├── registry.py             # Factory pattern & hàm explain_edges(...) thống nhất
│       │   └── baselines/              # [Baselines tham chiếu] (Kha phụ trách)
│       │       ├── random_edge.py      # Random Edge baseline
│       │       └── nearest_first.py    # Distance / Nearest-first baseline
│       │
│       ├── metrics/                    # [Metrics Module] Đánh giá chất lượng (Đức phụ trách)
│       │   ├── fidelity.py             # Fidelity- (drop) & Fidelity+ (inv) (BG08, BG09)
│       │   ├── agreement.py            # Jaccard@k, Kendall's tau-b, Cohen's kappa
│       │   └── ground_truth.py         # ROC-AUC, PR-AUC trên BA-Shapes motif
│       │
│       ├── evaluation/                 # [MỚI — Đức + Kha] Bộ đánh giá T03/T06/T09
│       │   ├── core.py                 # Baseline, chọn top-k và metrics dùng chung
│       │   ├── runner.py               # Audit đầu vào, chạy đánh giá và xuất kết quả
│       │   └── handover.py             # Sinh bảng T06 và cập nhật vùng kết quả README
│       │
│       └── pipelines/                  # [Pipelines Module] Chạy thực nghiệm hàng loạt
│           └── batch_runner.py         # Batch runner xuất edge_scores.csv & evaluation.csv (BG10)
│
├── configs/                            # Cấu hình YAML chính thức (Single Source of Truth)
│   ├── protocol_final.yaml             # Giao thức cuối kỳ v2 (SHA-256, seeds, budgets, stats)
│   └── datasets/                       # bashapes.yaml, cora.yaml
│
├── submission_midterm2/                # Bản nộp chính thức ngày 29/11/2026 (PDF, DOCX, PPTX, ZIP)
│
├── experiments/                        # Khung mô tả đề cương ban đầu (Exp 1 - Exp 8, tư liệu lịch sử)
│   ├── exp01_model_training/           # Huấn luyện GCN/GAT đa seed
│   ├── exp02_sanity_check/             # Kiểm tra motif BA-Shapes
│   ├── exp03_fidelity_curve/           # Đường cong fidelity theo ngân sách
│   ├── exp04_agreement/                # Đo mức độ đồng thuận giữa các explainer
│   ├── exp05_stability_variance/       # Phân rã phương sai seed explainer vs seed GNN
│   ├── exp06_controlled_variants/      # Khảo sát có hướng vs đối xứng hóa
│   ├── exp07_dataset_profiling/        # Khảo sát theo loại đồ thị
│   └── exp08_disagreement_analysis/    # Phân tích ca bất đồng & ca lỗi
│
├── notebooks/                          # Jupyter Notebooks minh chứng (commit lên GitHub)
│   ├── 01_midterm/                     # Minh chứng giai đoạn Giữa kỳ (T01 - T08)
│   │   ├── 01_fix_bashapes_gcn.ipynb   # Bước 1 (Thiện): Huấn luyện lại GCN fix Class 3 (93.57% test acc)
│   │   ├── 02_demo_explainers.ipynb    # Bước 2 (Thiện & Khôi): Chạy thử nghiệm 3 Explainers mẫu nhỏ
│   │   ├── 03_thien_pgexplainer_t05.ipynb # Bước 3 (Thiện): Thực thi batch PGExplainer trên 40 validation nodes
│   │   ├── 04_khoi_saliency_gnnexplainer_t05.ipynb # Bước 4 (Khôi): Thực thi batch Saliency, GNNExplainer, Baselines
│   │   ├── scores_thien.csv            # Điểm cạnh riêng của PGExplainer (4,176 dòng)
│   │   ├── scores_khoi.csv             # Điểm cạnh riêng của Saliency & GNNExplainer (8,352 dòng)
│   │   ├── edge_scores.csv             # File chuẩn hợp nhất 3 phương pháp bàn giao Nhóm 3 (12,528 dòng)
│   │   ├── edge_scores_with_baselines.csv # File mở rộng gồm cả Random & Nearest-First (20,880 dòng)
│   │   └── figures/                    # Thư mục hình ảnh trực quan hóa subgraph giải thích và biểu đồ phân phối
│   ├── 02_final_experiments/           # Minh chứng giai đoạn Cuối kỳ
│   └── 05_duc_kha_evaluation/           # [MỚI] Notebook và kết quả riêng Đức + Kha
│       ├── 01_baseline_evaluation.ipynb # Chạy/đọc kết quả; kiểm tra và trình bày từng phần
│       ├── audit_checks/               # Kết quả audit-only, tách khỏi đánh giá đầy đủ
│       └── results/                    # Kết quả đánh giá đầy đủ trên 40 validation node
│           ├── metrics.csv            # Metrics từng node/phương pháp/ngân sách/repeat
│           ├── summary.csv            # Mean, SD và số node hợp lệ của từng metric
│           ├── agreement.csv          # Agreement từng node và cặp phương pháp
│           ├── agreement_summary.csv  # Tổng hợp Jaccard và Kendall tau-b
│           ├── ranked_edges.csv       # Thứ hạng cạnh dùng lại cho mọi ngân sách
│           ├── runtime.csv            # Thời gian tạo điểm/xếp hạng, ghi thiếu nếu không có
│           ├── runtime_summary.csv    # Tổng hợp thời gian theo dataset/phương pháp
│           ├── audit.csv              # Kết quả kiểm tra đầu vào và xác minh graph
│           ├── dataset_stats.csv      # Số node và số cạnh ứng viên theo dataset
│           ├── errors.csv             # Lỗi trong lượt chạy (lượt hiện tại: 0)
│           ├── manifest.json          # Cấu hình, hash, trạng thái và nguồn kết quả
│           ├── bashapes_fidelity.png   # Đường cong fidelity BA-Shapes theo ngân sách
│           ├── cora_fidelity.png       # Đường cong fidelity Cora theo ngân sách
│           └── report.md              # Báo cáo tự sinh, nhận xét và giới hạn
│
├── scripts/                            # Scripts tiện ích cho nhóm
│   └── download_drive_assets.py        # Hướng dẫn đồng bộ checkpoint nặng từ Google Drive
│
├── docs/                               # Proposal, kế hoạch và bảng số liệu bàn giao
│   ├── BANG_SO_LIEU_MIDTERM_T05.md     # Bảng tổng hợp số liệu định lượng giữa kỳ chuẩn Zero-Mockup
│   ├── BANG_SO_LIEU_MIDTERM_T06_DUC_KHA.md # [MỚI] Bảng T06, agreement, runtime và nhận xét
│   ├── figures/                        # Bản sao lưu các hình ảnh minh chứng phục vụ slide & báo cáo
│   ├── SNA-Group09-C10-Mini-Proposal-v2.docx
│   └── SNA G09 – Kế hoạch baseline và báo cáo giữa kỳ.xlsx
│
├── tests/                              # Unit tests & Integration tests
│   ├── test_explainers.py              # Test nhanh module explainers (Saliency, GNNExplainer, PGExplainer)
│   ├── test_package.py                 # Test toàn diện package `sna`
│   ├── test_evaluation_duc_kha.py       # [MỚI] Kiểm tra logic baseline và metrics
│   └── test_evaluation_runner.py        # [MỚI] Kiểm tra luồng chạy và xuất kết quả
│
└── data/                               # Dữ liệu giữa kỳ (data.pt, gcn_ckpt.pt đã có trên Git)
    ├── bashapes/                       # Dữ liệu BA-Shapes và checkpoint GCN 93.57%
    └── cora/                           # Dữ liệu Cora và checkpoint GCN 83.60%
```



---



## 3. Chiến lược Lưu trữ: GitHub vs Google Drive



* **Đưa lên GitHub:**

  * Toàn bộ mã nguồn `src/`, `configs/`, `experiments/`, `scripts/`, `docs/`, `tests/`.

  * Toàn bộ **Jupyter Notebooks trong `notebooks/`** (đã chạy sẵn kết quả, số liệu và biểu đồ để làm **minh chứng kết quả** vĩnh viễn trên repo).

  * Các file bảng điểm kết quả (`scores_thien.csv`, `scores_khoi.csv`, `edge_scores.csv`, `edge_scores_with_baselines.csv`) phục vụ bàn giao giữa kỳ.

  * **Dữ liệu và checkpoint chính thức (~18 MB, từ 22/11/2026):** `data/{bashapes,cora}/{data.pt,gcn_ckpt.pt}` (giữa kỳ), `results/data/{bashapes,cora}/data.pt` và 10 checkpoint `results/checkpoints/{bashapes,cora}/gcn_s1000.pt`–`gcn_s1004.pt`. Clone về là chạy được, không cần tải gói riêng. Hash của từng file nằm trong JSON đi kèm; các script dừng nếu lệch.

  * `.gitignore` vẫn chặn mọi file `*.pt` khác; chỉ các file trên được ngoại lệ.

* **Lưu trên Google Drive (Các file nặng):**

  * Thư mục Drive nhóm: [Google Drive Nhóm 09](https://drive.google.com/drive/folders/1AXfG73xtbbCh3K1gopr-MDdEPYzaN51a?usp=sharing).

  * CSV điểm cạnh của lưới 5×5 (`results/scores/**/*.csv`, hàng trăm MB). `run_log.json` trên Git ghi SHA-256 của từng CSV để kiểm tra sau khi tải. Giải nén vào `results/scores/` rồi chạy `python scripts/check_scores.py results/scores/<dataset>`.



---



## 4. Kết Quả Thực Nghiệm Định Lượng Giữa Kỳ (Midterm Results - Zero-Mockup)



Toàn bộ số liệu dưới đây được tính toán trực tiếp trên 40 node validation (20 BA-Shapes + 20 Cora) với ngân sách top-5 cạnh quan trọng nhất ($k=5$), tuân thủ định dạng $\mu \pm \sigma$:



### 4.1. Đánh giá trên đồ thị cấu trúc BA-Shapes (Synthetic Motif)

- **Mô hình GCN:** Test Accuracy = 93.57%, Class 3 Recall = 93.75% (đã fix lỗi sụp đổ lớp 3).



| Phương pháp (Explainer) | Fidelity- (Drop) $\uparrow$ | Fidelity+ (Inv) $\downarrow$ | Motif ROC-AUC $\uparrow$ | Motif PR-AUC $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **PGExplainer** (Thiện) | $0.2475 \pm 0.3338$ | $0.3303 \pm 0.3874$ | **$0.8000 \pm 0.4000$** | **$0.8006 \pm 0.3988$** |
| **GNNExplainer** (Khôi) | $0.3088 \pm 0.3675$ | $0.2111 \pm 0.4151$ | $0.7392 \pm 0.1971$ | $0.7511 \pm 0.3803$ |
| **Saliency** (Khôi) | $0.3089 \pm 0.3271$ | **$0.0930 \pm 0.2214$** | $0.4206 \pm 0.3250$ | $0.6211 \pm 0.3132$ |
| **Nearest-First** (Baseline) | $0.3584 \pm 0.4036$ | $0.1061 \pm 0.2523$ | $0.7178 \pm 0.1233$ | $0.7565 \pm 0.3759$ |
| **Random** (Baseline) | $0.1742 \pm 0.2998$ | $0.3168 \pm 0.3567$ | $0.5299 \pm 0.0786$ | $0.7042 \pm 0.3529$ |



### 4.2. Đánh giá trên mạng trích dẫn Cora (Social/Citation Graph)

- **Mô hình GCN:** Test Accuracy = 83.60% (theo chuẩn phân chia Planetoid tác giả Yang et al. ICML 2016).



| Phương pháp (Explainer) | Fidelity- (Drop) $\uparrow$ | Fidelity+ (Inv) $\downarrow$ | Ghi chú học thuật |
| :--- | :---: | :---: | :--- |
| **GNNExplainer** (Khôi) | **$0.0316 \pm 0.0789$** | $-0.0504 \pm 0.2578$ | Tối ưu hóa mutual information cá thể |
| **Saliency** (Khôi) | **$0.0438 \pm 0.2466$** | $-0.0796 \pm 0.0869$ | Gradient bậc một nhạy với đặc trưng cục bộ |
| **PGExplainer** (Thiện) | $-0.0077 \pm 0.0726$ | $-0.0051 \pm 0.2495$ | Cần tăng dữ liệu huấn luyện MLP trên đồ thị thực |
| **Nearest-First** (Baseline) | $0.0062 \pm 0.2395$ | $-0.0609 \pm 0.1189$ | Giữ lân cận 1-hop |
| **Random** (Baseline) | $-0.0084 \pm 0.0665$ | $-0.0001 \pm 0.2311$ | Chọn cạnh ngẫu nhiên |



### 4.3. Bất đồng thuận trong giải thích GNN (The Disagreement Problem)

Đo lường mức độ trùng khớp Jaccard@5 giữa các cặp phương pháp:

- **BA-Shapes:**

  * PGExplainer vs GNNExplainer: Jaccard@5 = **$0.3839 \pm 0.3390$** | Kendall's Tau = $+0.1322 \pm 0.2257$

  * PGExplainer vs Saliency: Jaccard@5 = $0.3712 \pm 0.3157$ | Kendall's Tau = $-0.0504 \pm 0.2435$

  * GNNExplainer vs Saliency: Jaccard@5 = **$0.4190 \pm 0.3873$** | Kendall's Tau = $-0.0381 \pm 0.4498$

- **Cora:**

  * PGExplainer vs GNNExplainer: Jaccard@5 = $0.3137 \pm 0.3545$ | Kendall's Tau = $+0.1016 \pm 0.2899$

  * PGExplainer vs Saliency: Jaccard@5 = $0.2923 \pm 0.3598$ | Kendall's Tau = $+0.1221 \pm 0.3069$

  * GNNExplainer vs Saliency: Jaccard@5 = $0.2685 \pm 0.3416$ | Kendall's Tau = $+0.0157 \pm 0.4120$



---



## 5. Hướng dẫn Cài đặt & Sử dụng (Quickstart)



### Kích hoạt môi trường (Conda hoặc venv)

```powershell

# Kích hoạt conda môi trường của nhóm

conda activate sna_g09



# Hoặc kích hoạt virtual environment

.venv\Scripts\activate

```



### Cài đặt package ở chế độ Editable (`-e`)

```powershell
# Chạy ngay tại thư mục gốc repository
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

### Chạy kiểm thử tự động (Unit & Integration Tests)

```powershell
# Chạy kiểm thử tự động trên CPU với 2 luồng (theo configs/protocol_final.yaml)
$env:PYTHONPATH="src"; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
python -m pytest tests/ -q
```

**Kết quả:** toàn bộ kiểm thử trong `tests/` đều pass trên CPU 2 luồng (giao thức cuối kỳ khóa CPU tất định; kiểm thử nạp dữ liệu, checkpoint GCN, 3 Explainer + 2 Baselines, trích xuất cạnh ứng viên 2-hop, Fidelity/Agreement, bộ đánh giá v2 và kiểm tra toàn vẹn).

## Kết quả cuối kỳ và cách chạy lại (PN2, PN3)

Dữ liệu (`results/data`, `data/*/data.pt`) và 10 checkpoint (`results/checkpoints`) đã có trên Git, nên clone về là chạy được.
Mọi bước dưới đây chạy trên **CPU, 2 luồng** như `configs/protocol_final.yaml`. Hãy đặt `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`:
PGExplainer rất nhạy với nhiễu số học, đổi số luồng sẽ đổi điểm (xem `results/analysis/a2/pg_thread_sensitivity.csv`).
Cùng số luồng thì điểm trùng tuyệt đối.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# 1. Lưới 5 GNN x 5 seed explainer (lặp lại cho --gnn-seeds 1000..1004 và cả bashapes, cora)
python scripts/run_explainers.py --dataset bashapes --split test --gnn-seeds 1000 \
  --explainer-seeds 0 1 2 3 4 --methods saliency gnnexplainer pgexplainer \
  --protocol-saliency --primary-gnn-seed 1000 --gnn-size-loss-mode sum --device cpu \
  --out-dir <thư mục ngoài repo> --resume
python scripts/check_scores.py <thư mục ngoài repo>/bashapes            # phải in PASS
# 2. Bộ đánh giá v2 (chạy --parts-only cho từng g=1000..1004 trước rồi --aggregate; làm tương tự cho cora)
python scripts/evaluate.py --dataset bashapes --scores-root <thư mục ngoài repo> --out <eval>/bashapes_test --gnn-seeds 1000 --parts-only
python scripts/evaluate.py --dataset bashapes --scores-root <thư mục ngoài repo> --out <eval>/bashapes_test --gnn-seeds 1000 1001 1002 1003 1004 --aggregate
# 3. Phân tích (ghi ra <thư mục đầu ra> riêng để không ghi đè tệp đóng băng trong results/ và docs/)
python scripts/analyze_variance.py --eval-root <eval> --out <out>/analysis/a2 --figures <out>/figures                                # FB-2
python scripts/error_analysis.py --scores <thư mục ngoài repo>/bashapes --t2-t3 results/analysis/a3_t2_t3/t2_t3_by_node.csv --out <out>/analysis/a3_final  # FB-3
python scripts/summarize_main_results.py --eval-root <eval> --out <out>/analysis/main                                               # Mục 5
python scripts/analyze_ensemble.py --scores-root <thư mục ngoài repo> --eval-root <eval> --a2-dir <out>/analysis/a2 --out <out>/analysis/d1 --doc <out>/analysis/d1/D1_SUMMARY.md  # Mục 8 (D1)
python scripts/export_post_submission_errata.py --eval-root <eval> --out <out>/analysis/main                                        # Bảng đính chính Saliency & Wilcoxon-Holm
```

Các CSV điểm thô và bảng lớn (khoảng 500 MB, nén 80 MB) không nằm trên Git; nén trong
`PN2_final_results_20261123.zip` trên Drive nhóm, kèm `SHA256SUMS.txt`. `run_log.json` trong
`results/scores/` ghi SHA-256 của từng CSV nên kiểm tra được sau khi tải về.

| Phần báo cáo | Bảng / hình | File nguồn |
|---|---|---|
| Mục 5, kết quả chính | Fidelity, AUROC, AP, precision (CI 95%) | `results/analysis/main/` |
| Mục 6, FB-2 | Bảng A2-1, A2-2, A2-3, Hình A2 | `results/analysis/a2/`, `docs/figures/final/a2_*.png`, `docs/BANG_SO_LIEU_FB2_INSTABILITY.md` |
| Mục 7, FB-3 | Bảng A3-0 đến A3-2, case study | `results/analysis/a3_final/`, `docs/figures/final/a3_node_*.png`, `docs/PHAN_TICH_LOI_ERROR_ANALYSIS.md` |
| Mục 8, D1 | Seed-Ensemble | `results/analysis/d1/`, `docs/BANG_SO_LIEU_D1_SEED_ENSEMBLE.md` |
| Báo cáo | Bản đầy đủ | `docs/BAO_CAO_CUOI_KY.md` |

## Quy trình cuối kỳ của PN1

Chạy từ thư mục gốc repository với Python 3.12 trên Linux x86_64:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python scripts/prepare_datasets.py --bashapes-data /path/to/bashapes/data.pt --cora-data /path/to/cora/data.pt
python scripts/make_node_lists.py
python scripts/train_gnn.py --dataset bashapes
python scripts/train_gnn.py --dataset cora
python scripts/analyze_degree_mechanisms.py
python scripts/reproduce_all.py --smoke
```

`prepare_datasets.py` đưa hai `data.pt` gốc vào `results/data` sau khi kiểm tra
SHA-256 theo giao thức. Dùng BA-Shapes từ `data_goc_giuaki_BAShapes_Cora.zip` và
Cora từ `02_Du_lieu.zip`. Nếu còn bản BA-Shapes tái dựng trong `results/data`,
hãy giữ bản cũ ở thư mục riêng hoặc chạy bằng `--data-root` mới. Các danh sách test trong `data/*/test_nodes.json`
ghi SHA-256 của dữ liệu tương ứng. File YAML trong `configs/datasets/` là nguồn
cấu hình train cuối kỳ. Bảng checkpoint nằm ở `results/checkpoints/checkpoint_table.csv`,
kết quả T2–T3 nằm ở `results/analysis/a3_t2_t3/`.

Kiểm tra toàn bộ test với dữ liệu và checkpoint **của lượt chạy mới**:

```bash
python scripts/prepare_integration_assets.py
SNA_DATA_ROOT="$PWD/results/test-assets" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest tests/ -q
```

Trên clone sạch, chạy smoke với cả hai tham số `--bashapes-data` và `--cora-data`
như ở bước chuẩn bị dữ liệu. Smoke tạo kết quả riêng dưới `results/smoke/`.
Lệnh đầy đủ `python scripts/reproduce_all.py` (không có `--smoke`) ghi toàn bộ dữ liệu sao chép, danh sách nút, 10 checkpoint mới,
lưới ba phương pháp (GNNExplainer với `--gnn-size-loss-mode sum`), `check_scores`, bộ đánh giá v2, FB-2, FB-3, kết quả chính, D1 và hình vào thư mục cách ly `results/repro_run/` (hoặc `--out-root`) để không thay đổi các tệp đóng băng trên Git.
Chuỗi này mất vài giờ trên CPU và train lại checkpoint không cho cùng SHA-256 với bản đã nộp (mốc tái lập là hash file `.pt` trong
`results/checkpoints/`); để tái tạo đúng số của báo cáo, hãy dùng checkpoint trên Git và chạy từng bước theo mục "Kết quả cuối kỳ và cách chạy lại" ở trên. Các seed, đường dẫn
checkpoint, danh sách test và cột CSV theo [giao thức](configs/protocol_final.yaml).

Các notebook và bảng giữa kỳ là tư liệu lịch sử. Xem [biên bản GATE 0](docs/GATE0_TAI_LAP_GIUA_KY.md)
để biết dữ liệu nào đã xác minh theo manifest giữa kỳ. Dùng
`python scripts/download_drive_assets.py --root /path/to/assets --manifest /path/to/manifest.json`
để kiểm tra gói bàn giao theo SHA-256.
