# road-damage-dg

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Cross-country road damage detection and segmentation with domain generalization using YOLO and RT-DETR.

## Cài đặt môi trường
Yêu cầu: Python 3.11, [uv](https://docs.astral.sh/uv/)

### Local Machine

Chọn extra theo phiên bản CUDA mà driver hỗ trợ (`nvidia-smi`, dòng `CUDA Version`):

| Máy | Lệnh |
|---|---|
| Driver CUDA >= 13.0 | `uv sync --extra cu130` |
| Driver CUDA 12.8–12.9 | `uv sync --extra cu128` |
| Không có GPU | `uv sync --extra cpu` |

> **Không chạy `uv sync` trơn** (không có `--extra`): torch sẽ lấy từ PyPI, trên Windows là
> bản CPU. Chạy code bằng `uv run --extra <tên> ...` hoặc `uv run --no-sync ...`.
>
> Extra `cu130` đang ghim `torch==2.14.1` và `torchvision==0.29.1` vì index CUDA 13.0
> không có torchvision mới hơn; torchvision lấy từ PyPI trên Windows là bản CPU. Khi nâng
> cấp, xem index (`https://download.pytorch.org/whl/cu130/torchvision/`) rồi sửa pin.

Kiểm tra (phải ra version có đuôi `+cuXXX` và `True`):

```bash
uv run --no-sync python -c "import torch, torchvision; from torchvision.ops import nms; b=torch.tensor([[0,0,10,10],[1,1,11,11.]],device='cuda'); s=torch.tensor([0.9,0.8],device='cuda'); print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), nms(b,s,0.5))"
```

### Kaggle
Không dùng uv, dùng torch có sẵn của Kaggle:

```bash
git clone <repo> && cd <repo>
pip install -e .
```

## Dữ liệu

Dataset: **RDD2022** (CRDDC'2022), `47,420` ảnh từ 6 nước (Nhật, Ấn Độ, Séc, Na Uy, Mỹ, Trung Quốc) 

4 class: 
- D00 (nứt dọc)
- D10 (nứt ngang)
- D20 (nứt da cá sấu)
- D40 (ổ gà)

Nguồn tải: [FigShare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
  (hoặc bản chính thức từ [sekilab](https://github.com/sekilab/RoadDamageDetector), tải được từng nước riêng).

Giải nén vào `data/raw/RDD2022/`:
```
data/raw/RDD2022/
├── China_Drone/        (chỉ có train)
├── China_MotorBike/
├── Czech/
├── India/
├── Japan/
├── Norway/
└── United_States/
```

- `data/` không nằm trong git. Dữ liệu đã chuyển sang định dạng YOLO nằm ở `data/processed/`
  (sinh bằng `python -m rdd.dataset`, xem phần tiếp theo).
- Test set chính thức **không có annotation**; nộp kết quả lên
  [CRDDC'2022](https://crddc2022.sekilab.global/submissions/) để lấy điểm chính thức.
- License ảnh: CC BY-SA 4.0. Không đưa ảnh vào repo.


## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         rdd and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── rdd   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes rdd a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

