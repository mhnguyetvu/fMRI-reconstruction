# fMRI → Image Reconstruction (NSD Baseline)

Tái tạo hình ảnh từ tín hiệu não người (fMRI Decoding) sử dụng MLP + Stable Diffusion.

**Dataset:** [Natural Scenes Dataset (NSD)](https://naturalscenesdataset.org/) — Subject 01  
**Pipeline:** fMRI Betas → Brain2CLIP MLP → Stable Diffusion 2.1-UnCLIP → Ảnh tái tạo

---

## Mục lục

1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Yêu cầu phần cứng](#2-yêu-cầu-phần-cứng)
3. [Cài đặt môi trường](#3-cài-đặt-môi-trường)
4. [Tải dữ liệu NSD](#4-tải-dữ-liệu-nsd)
5. [Tạo ảnh COCO cho các trial](#5-tạo-ảnh-coco-cho-các-trial)
6. [Trích xuất CLIP Features](#6-trích-xuất-clip-features)
7. [Train mô hình Brain2CLIP](#7-train-mô-hình-brain2clip)
8. [Tái tạo ảnh](#8-tái-tạo-ảnh)
9. [Đánh giá kết quả](#9-đánh-giá-kết-quả)
10. [Deploy lên GPU Server](#10-deploy-lên-gpu-server)
11. [Cấu hình nâng cao](#11-cấu-hình-nâng-cao)

---

## 1. Cấu trúc thư mục

```
fMRI/
├── data/                              ← Dữ liệu (gitignored, phải tự tải)
│   ├── betas_session01.nii.gz         ← fMRI beta maps, session 01 (750 trials)
│   ├── betas_session02.nii.gz         ← (tuỳ chọn, thêm session để tăng data)
│   ├── ...
│   ├── nsd_expdesign.mat              ← Experimental design (NSD metadata)
│   ├── nsd_stim_info_merged.txt       ← Mapping NSD ID → COCO image ID
│   ├── prf-visualrois.nii.gz          ← ROI mask: V1, V2, V3, V4
│   ├── clip_features.pt               ← [Tạo ở Bước 6]
│   └── session01_image_ids.csv        ← [Tạo ở Bước 5a]
│
├── stimuli/
│   └── session01/                     ← [Tạo ở Bước 5b] 750 ảnh COCO đã crop
│
├── src/
│   ├── nsd_dataset.py                 ← Load fMRI data + ROI selection
│   ├── image_features.py              ← Trích xuất CLIP features
│   ├── utils.py
│   ├── analyze_session01_design.py    ← Phân tích experimental design
│   ├── download_session01_images.py   ← Tải ảnh COCO
│   └── decoding/
│       ├── model.py                   ← Brain2CLIP MLP
│       ├── train.py                   ← Training script
│       ├── reconstruct.py             ← Tái tạo ảnh (cần GPU)
│       └── evaluate.py                ← Tính metrics
│
├── configs/
│   └── brain2clip.yaml                ← Toàn bộ cấu hình ở đây
│
├── outputs/                           ← [Tạo khi train/reconstruct]
│   ├── brain2clip/                    ← Checkpoints + training log
│   └── reconstructions/               ← Ảnh tái tạo
│
└── requirements.txt
```

---

## 2. Yêu cầu phần cứng

| Bước | CPU | RAM | GPU |
|------|-----|-----|-----|
| Bước 1–6 (chuẩn bị data) | Any | ≥ 16 GB | Không cần |
| Bước 7 (train MLP) | Any | ≥ 32 GB | Khuyến nghị (A100: ~3 phút) |
| Bước 8 (tái tạo ảnh) | Any | ≥ 32 GB | **Bắt buộc ≥ 8 GB VRAM** |
| Bước 9 (evaluate) | Any | ≥ 8 GB | Không cần |

> **Gợi ý:** Làm Bước 1–7 trên máy local (hoặc CPU server). Chỉ cần GPU cho Bước 8.

---

## 3. Cài đặt môi trường

```bash
# Clone repo
git clone https://github.com/<username>/fmri-decoding.git
cd fmri-decoding

# Tạo virtual environment
python -m venv .venv

# Kích hoạt (Windows)
.venv\Scripts\activate

# Kích hoạt (Linux/Mac)
source .venv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt
```

> **Lưu ý PyTorch:** Nếu máy có GPU, cài bản CUDA:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

---

## 4. Tải dữ liệu NSD

Truy cập [NSD Data (AWS)](https://naturalscenesdataset.org/data_access.html) và tải về các file sau. Đặt tất cả vào thư mục `data/`:

### 4a. File bắt buộc

| File | Nguồn | Mô tả |
|------|-------|-------|
| `betas_session01.nii.gz` | NSD AWS | fMRI beta maps, session 01 |
| `nsd_expdesign.mat` | NSD AWS | Mapping trial → image ID |
| `nsd_stim_info_merged.txt` | NSD AWS | Metadata của 73k ảnh NSD |
| `prf-visualrois.nii.gz` | NSD AWS | ROI mask: V1-V4 |

Đường dẫn điển hình trên NSD AWS:
```
# Beta files
s3://natural-scenes-dataset/nsddata_betas/ppdata/subj01/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_session01.nii.gz

# ROI file
s3://natural-scenes-dataset/nsddata/ppdata/subj01/func1pt8mm/roi/prf-visualrois.nii.gz

# Metadata (dùng chung cho mọi subject)
s3://natural-scenes-dataset/nsddata/experiments/nsd/nsd_expdesign.mat
s3://natural-scenes-dataset/nsddata/experiments/nsd/nsd_stim_info_merged.txt
```

Có thể tải bằng [AWS CLI](https://aws.amazon.com/cli/):
```bash
aws s3 cp s3://natural-scenes-dataset/... data/ --no-sign-request
```

### 4b. Tuỳ chọn: Thêm session để có nhiều data

Nếu tải thêm session 02–05, đặt vào `data/` và bỏ comment trong `configs/brain2clip.yaml`:

```yaml
data:
  beta_files:
    - "data/betas_session01.nii.gz"
    - "data/betas_session02.nii.gz"   
    - "data/betas_session03.nii.gz"
    - "data/betas_session04.nii.gz"
    - "data/betas_session05.nii.gz"
```

> **Tại sao cần nhiều session?**  
> 1 session = 750 trials → model yếu, dễ overfit.  
> 5 sessions = 3750 trials → kết quả ổn định, đủ để làm baseline báo.

---

## 5. Tạo ảnh COCO cho các trial

NSD không lưu trực tiếp ảnh hiển thị. Bạn phải tải lại từ COCO và áp dụng đúng phép crop như trong thí nghiệm gốc.

### 5a. Phân tích experimental design

```bash
python src/analyze_session01_design.py
```

**Output:** `data/session01_image_ids.csv` — bảng ánh xạ từng trial → COCO image ID.

### 5b. Tải và crop 750 ảnh COCO

```bash
python src/download_session01_images.py
```

**Output:** `stimuli/session01/` — 750 ảnh đã crop về đúng 425×425 px như scanner hiển thị.

```
stimuli/session01/
├── trial0000_nsd262_coco262145.jpg
├── trial0001_nsd5022_coco16977.jpg
└── ...  (750 files tổng cộng)
```

> Tải 750 ảnh từ internet mất ~10–20 phút tùy tốc độ mạng.  
> Nếu có sẵn bộ COCO train2017 ở local, truyền thêm `--coco_dir /path/to/train2017` để skip tải.

---

## 6. Trích xuất CLIP Features

Bước này tạo ra "nhãn" (ground truth) cho training: mỗi ảnh COCO được biến thành một vector CLIP 512 chiều.

```bash
python src/image_features.py \
    --image_dir stimuli/session01 \
    --output data/clip_features.pt \
    --encoder clip
```

**Output:** `data/clip_features.pt`

```
{
  "features": Tensor(750, 512),   # 750 ảnh × 512-dim CLIP embedding
  "file_names": [...]              # Tên file ảnh tương ứng
}
```

> Chạy được trên CPU (~5 phút). Trên GPU nhanh hơn 10×.

---

## 7. Train mô hình Brain2CLIP

Dạy MLP học cách ánh xạ `fMRI (ROI voxels) → CLIP embedding (512-dim)`.

```bash
python src/decoding/train.py --config configs/brain2clip.yaml
```

**Tùy chỉnh nhanh qua CLI:**
```bash
python src/decoding/train.py \
    --config configs/brain2clip.yaml \
    --epochs 300 \
    --batch_size 128 \
    --top_k 10000     # Chỉ dùng khi voxel_selection="top_k"
```

**Kết quả mong đợi trong quá trình train:**
```
[1/5] Loading fMRI beta data...
  Session 1: (750, 6437)          ← 6437 voxels ROI V1-V4
  Total: (750, 6437)

[5/5] Training for 200 epochs...
Epoch    1/200 | loss 0.9800/0.9750 | cos 0.025/0.020 | lr 3.00e-04
Epoch   50/200 | loss 0.6200/0.6500 | cos 0.380/0.350 | lr 1.50e-04
Epoch  200/200 | loss 0.4000/0.4500 | cos 0.600/0.550 | lr 3.00e-06

Best val cosine similarity: 0.5523
Checkpoint saved: outputs/brain2clip/best_brain2clip.pt
```

**Metric chính — Cosine Similarity:**

| Giá trị | Ý nghĩa |
|---------|---------|
| 0.0 | Ngẫu nhiên — model chưa học được gì |
| 0.3 | Baseline tạm được |
| 0.5+ | Đủ để tái tạo ra ảnh có ý nghĩa |
| 0.7+ | SOTA (cần nhiều data hơn) |

**Output:**
```
outputs/brain2clip/
├── best_brain2clip.pt      ← Checkpoint tốt nhất
├── train_log.json          ← Lịch sử training
├── train_curve.png         ← Biểu đồ cosine similarity
├── scaler_mean.npy         ← Tham số chuẩn hoá (dùng lại khi inference)
├── scaler_scale.npy
├── val_indices.npy         ← Index của validation set (để tái tạo đúng)
└── train_indices.npy
```

> **Trên A100:** ~3 phút / 200 epochs (batch_size=128)  
> **Trên CPU:** ~45–90 phút

---

## 8. Tái tạo ảnh

Dùng model đã train + Stable Diffusion để "vẽ" lại những gì subject nhìn thấy.

> ⚠️ **Bước này cần GPU ≥ 8 GB VRAM.**  
> Lần đầu chạy: tự động tải ~8 GB model weights từ HuggingFace.

```bash
# Tái tạo toàn bộ validation set (~112 ảnh)
python src/decoding/reconstruct.py \
    --checkpoint outputs/brain2clip/best_brain2clip.pt \
    --config configs/brain2clip.yaml

# Test nhanh với 5 ảnh (kiểm tra pipeline trước)
python src/decoding/reconstruct.py \
    --checkpoint outputs/brain2clip/best_brain2clip.pt \
    --config configs/brain2clip.yaml \
    --n_trials 5

# Tái tạo 1 trial cụ thể (trial index 0)
python src/decoding/reconstruct.py \
    --checkpoint outputs/brain2clip/best_brain2clip.pt \
    --config configs/brain2clip.yaml \
    --trial_idx 0
```

**Output:**
```
outputs/reconstructions/
├── trial_0017_original.png        ← Ảnh người đó thực sự nhìn
├── trial_0017_reconstructed.png   ← Ảnh AI vẽ từ tín hiệu não
├── trial_0055_original.png
├── trial_0055_reconstructed.png
├── ...
└── reconstruction_grid.png        ← Lưới so sánh tất cả các cặp
```

---

## 9. Đánh giá kết quả

```bash
python src/decoding/evaluate.py \
    --reconstruction_dir outputs/reconstructions \
    --output_dir outputs/eval
```

**Metrics được tính:**

| Metric | Ý nghĩa | Baseline (1 session) | Tốt (5 sessions) |
|--------|---------|----------------------|------------------|
| Pixel Correlation | Giống nhau ở cấp độ pixel | ~0.05 | ~0.20 |
| SSIM | Giống nhau về cấu trúc | ~0.15 | ~0.30 |
| CLIP Cosine Sim | Giống nhau về ngữ nghĩa | ~0.35 | ~0.55 |
| Top-1 Retrieval | Tìm lại đúng ảnh trong tập 112 ảnh | ~15% | ~40% |

**Output:**
```
outputs/eval/
├── metrics.json       ← Kết quả số
└── metric_plots.png   ← Biểu đồ histogram
```

---

## 10. Deploy lên GPU Server

### Bước 10a: Đẩy code lên Git

```bash
git add .
git commit -m "Ready for GPU training"
git push origin main
```

> File trong `data/`, `stimuli/`, `outputs/` đã được `.gitignore`. Chỉ code và config được push lên.

### Bước 10b: Trên GPU Server — Clone và cài môi trường

```bash
git clone https://github.com/<username>/fmri-decoding.git
cd fmri-decoding
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 10c: Copy dữ liệu lên server

**Cách 1 — rsync (khuyên dùng):**
```bash
# Chạy từ máy local
rsync -avz --progress \
    d:/fMRI/data/ \
    username@server-ip:/home/username/fmri-decoding/data/

rsync -avz --progress \
    d:/fMRI/stimuli/ \
    username@server-ip:/home/username/fmri-decoding/stimuli/
```

**Cách 2 — scp:**
```bash
scp -r "d:/fMRI/data/" username@server-ip:/home/username/fmri-decoding/data/
scp -r "d:/fMRI/stimuli/" username@server-ip:/home/username/fmri-decoding/stimuli/
```

**Cách 3 — nếu server cần tải từ NSD AWS trực tiếp:**
```bash
# Tải thẳng trên server
aws s3 cp s3://natural-scenes-dataset/... data/ --no-sign-request
```

### Bước 10d: Chạy pipeline trên server

```bash
# Kiểm tra GPU
nvidia-smi

# [Bỏ qua nếu đã có] Tạo CLIP features
python src/image_features.py \
    --image_dir stimuli/session01 \
    --output data/clip_features.pt \
    --encoder clip

# Train Brain2CLIP (~3 phút trên A100)
python src/decoding/train.py \
    --config configs/brain2clip.yaml \
    --epochs 200 \
    --batch_size 128

# Tái tạo 5 ảnh test trước (~10 phút)
python src/decoding/reconstruct.py \
    --checkpoint outputs/brain2clip/best_brain2clip.pt \
    --config configs/brain2clip.yaml \
    --n_trials 5

# Tái tạo toàn bộ validation set
python src/decoding/reconstruct.py \
    --checkpoint outputs/brain2clip/best_brain2clip.pt \
    --config configs/brain2clip.yaml

# Đánh giá
python src/decoding/evaluate.py \
    --reconstruction_dir outputs/reconstructions

# Kéo kết quả về máy local
rsync -avz username@server-ip:/home/username/fmri-decoding/outputs/ d:/fMRI/outputs/
```

---

## 11. Cấu hình nâng cao

Mọi siêu tham số được kiểm soát từ `configs/brain2clip.yaml`.

### Thêm sessions (cách nhanh nhất để cải thiện kết quả)

```yaml
data:
  beta_files:
    - "data/betas_session01.nii.gz"
    - "data/betas_session02.nii.gz"   # ← Bỏ comment
    - "data/betas_session03.nii.gz"
    - "data/betas_session04.nii.gz"
    - "data/betas_session05.nii.gz"
```

### Chuyển từ ROI sang Top-K Variance

```yaml
data:
  voxel_selection: "top_k"    # Thay "roi" → "top_k"
  top_k_voxels: 10000
```

### Điều chỉnh model size theo GPU

| GPU VRAM | `hidden_dims` | `batch_size` |
|----------|---------------|-------------|
| 8 GB (RTX 3080) | `[2048, 1024, 512]` | 64 |
| 16 GB (A5000) | `[4096, 2048, 1024]` | 128 |
| 40/80 GB (A100) | `[4096, 2048, 1024]` | 256 |

### Dùng CLIP ViT-L/14 (768-dim, mạnh hơn)

```bash
python src/image_features.py \
    --image_dir stimuli/session01 \
    --output data/clip_large_features.pt \
    --encoder clip-large

# Sau đó cập nhật config
# clip_features: "data/clip_large_features.pt"
# clip_dim: 768
```

---

## Tài liệu tham khảo

| Paper | Venue | Link |
|-------|-------|------|
| NSD Dataset | Nature Neuroscience 2022 | [Link](https://www.nature.com/articles/s41593-021-00962-x) |
| Mind-Eye | NeurIPS 2023 | [Link](https://arxiv.org/abs/2305.18274) |
| Mind-Eye2 | CVPR 2024 | [Link](https://arxiv.org/abs/2403.06471) |
| Brain-Diffuser | arXiv 2023 | [Link](https://arxiv.org/abs/2303.05334) |
| Algonauts 2023 | Challenge | [Link](https://arxiv.org/abs/2301.03198) |
