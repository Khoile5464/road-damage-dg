"""Đọc RDD2022 thành pandas DataFrame để phân tích.

Dùng trong notebook:

    from rdd import dataset
    images, boxes = dataset.load_annotations()

Chạy CLI để tạo (hoặc tạo lại) cache và in bảng tóm tắt:

    python -m rdd.dataset --refresh
"""

from collections.abc import Iterable
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from loguru import logger
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import typer

from rdd.config import INTERIM_DATA_DIR, RAW_DATA_DIR

RDD2022_DIR = RAW_DATA_DIR / "RDD2022"

DOMAINS = [
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
]
SPLITS = ["train", "test"]
CLASSES = ["D00", "D10", "D20", "D40"]
CLASS_NAMES = {
    "D00": "nứt dọc",
    "D10": "nứt ngang",
    "D20": "nứt da cá sấu",
    "D40": "ổ gà",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGE_COLUMNS = ["domain", "split", "image_id", "rel_path", "img_w", "img_h"]
BOX_COLUMNS = ["domain", "split", "image_id", "label", "xmin", "ymin", "xmax", "ymax"]

app = typer.Typer()


# --------------------------------------------------------------------------------------------
# Đọc dữ liệu thô
# --------------------------------------------------------------------------------------------
def find_domain_dir(domain: str, root: Path = RDD2022_DIR) -> Path:
    """Trả về thư mục chứa `train/` của một nước, chấp nhận cả kiểu giải nén lồng nhiều tầng."""
    root = Path(root)
    candidates = [
        root / domain,
        root / domain / domain,
        root / "RDD2022" / domain,
        root / "RDD2022" / domain / domain,
    ]
    for path in candidates:
        if (path / "train").is_dir():
            return path
    raise FileNotFoundError(f"Không tìm thấy {domain}/train trong {root}")


def _list_images(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(
        e.name for e in os.scandir(folder) if Path(e.name).suffix.lower() in IMAGE_SUFFIXES
    )


def parse_xml(path: Path) -> tuple[int, int, list[tuple]]:
    """Đọc một annotation Pascal VOC. Trả về (width, height, [(label, x1, y1, x2, y2), ...])."""
    root = ET.parse(path).getroot()
    width = int(float(root.findtext("size/width", "0")))
    height = int(float(root.findtext("size/height", "0")))
    objects = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        coords = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        objects.append((obj.findtext("name"), *coords))
    return width, height, objects


def _scan(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quét toàn bộ dataset. Tập test không có annotation nên không có kích thước và box."""
    image_rows, box_rows = [], []
    for domain in DOMAINS:
        base = find_domain_dir(domain, root)
        for split in SPLITS:
            image_dir = base / split / "images"
            names = _list_images(image_dir)
            for name in tqdm(names, desc=f"{domain}/{split}"):
                image_id = Path(name).stem
                width = height = np.nan
                xml_path = base / split / "annotations" / "xmls" / f"{image_id}.xml"
                if split == "train":
                    if xml_path.is_file():
                        width, height, objects = parse_xml(xml_path)
                        box_rows += [(domain, split, image_id, *obj) for obj in objects]
                    else:
                        logger.warning(f"Thiếu annotation: {xml_path}")
                rel_path = (image_dir / name).relative_to(root).as_posix()
                image_rows.append((domain, split, image_id, rel_path, width, height))

    images = pd.DataFrame(image_rows, columns=IMAGE_COLUMNS)
    boxes = pd.DataFrame(box_rows, columns=BOX_COLUMNS)
    return images, boxes


def _add_derived_columns(
    images: pd.DataFrame, boxes: pd.DataFrame, root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["domain", "split", "image_id"]
    boxes = boxes.merge(images[keys + ["img_w", "img_h"]], on=keys, how="left")

    boxes["box_w"] = boxes["xmax"] - boxes["xmin"]
    boxes["box_h"] = boxes["ymax"] - boxes["ymin"]
    boxes["is_core"] = boxes["label"].isin(CLASSES)
    boxes["is_valid"] = (boxes["box_w"] > 0) & (boxes["box_h"] > 0)
    # Tâm và diện tích chuẩn hoá theo ảnh (0..1); box suy biến để NaN
    boxes["cx"] = (boxes["xmin"] + boxes["xmax"]) / 2 / boxes["img_w"]
    boxes["cy"] = (boxes["ymin"] + boxes["ymax"]) / 2 / boxes["img_h"]
    valid_w = boxes["box_w"].where(boxes["is_valid"])
    valid_h = boxes["box_h"].where(boxes["is_valid"])
    boxes["area_ratio"] = valid_w * valid_h / (boxes["img_w"] * boxes["img_h"])
    boxes["aspect"] = valid_w / valid_h

    counts = boxes.groupby(keys).agg(n_boxes=("label", "size"), n_core_boxes=("is_core", "sum"))
    images = images.merge(counts, left_on=keys, right_index=True, how="left")
    for col in ["n_boxes", "n_core_boxes"]:
        # Train không có box -> 0; test không có nhãn -> NA
        filled = images[col].fillna(0).astype("Int64")
        images[col] = filled.mask(images["split"] == "test")

    images["path"] = [str(Path(root) / p) for p in images["rel_path"]]
    return images.reset_index(drop=True), boxes.reset_index(drop=True)


def load_annotations(
    domains: str | Iterable[str] | None = None,
    split: str | None = None,
    root: Path = RDD2022_DIR,
    cache_dir: Path | None = INTERIM_DATA_DIR,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về hai DataFrame `(images, boxes)`.

    Args:
        domains: một hoặc nhiều nước trong `DOMAINS`; None = tất cả.
        split: "train", "test" hoặc None (cả hai).
        root: thư mục đã giải nén RDD2022.
        cache_dir: nơi lưu CSV để lần sau đọc nhanh; None = không cache.
        refresh: đọc lại từ XML dù đã có cache.

    `images`: mỗi dòng một ảnh (domain, split, image_id, path, img_w, img_h,
    n_boxes, n_core_boxes).
    `boxes`: mỗi dòng một box (label, toạ độ pixel, box_w, box_h, cx, cy, area_ratio,
    aspect, is_core, is_valid). Giữ cả nhãn ngoài 4 class và box lỗi; tự lọc khi cần.

    Cache chỉ dùng cho `root` mặc định. Dữ liệu thô thay đổi thì gọi với `refresh=True`.
    """
    domains = [domains] if isinstance(domains, str) else list(domains or DOMAINS)
    unknown = sorted(set(domains) - set(DOMAINS))
    if unknown:
        raise ValueError(f"Domain không hợp lệ: {unknown}. Chọn trong {DOMAINS}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS} hoặc None")

    root = Path(root)
    use_cache = cache_dir is not None and root == RDD2022_DIR
    if use_cache:
        image_cache = Path(cache_dir) / "rdd2022_images.csv"
        box_cache = Path(cache_dir) / "rdd2022_boxes.csv"

    if use_cache and not refresh and image_cache.is_file() and box_cache.is_file():
        images = pd.read_csv(image_cache, dtype={"image_id": str})
        boxes = pd.read_csv(box_cache, dtype={"image_id": str, "label": str})
    else:
        images, boxes = _scan(root)
        if use_cache:
            image_cache.parent.mkdir(parents=True, exist_ok=True)
            images.to_csv(image_cache, index=False)
            boxes.to_csv(box_cache, index=False)
            logger.info(f"Đã lưu cache vào {image_cache.parent}")

    images, boxes = _add_derived_columns(images, boxes, root)

    def select(df: pd.DataFrame) -> pd.DataFrame:
        mask = df["domain"].isin(domains)
        if split is not None:
            mask &= df["split"] == split
        return df[mask].reset_index(drop=True)

    return select(images), select(boxes)


# --------------------------------------------------------------------------------------------
# Bảng tóm tắt
# --------------------------------------------------------------------------------------------
def summarize_domains(images: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Số ảnh, số box và tỷ lệ ảnh train không có box thuộc 4 class, theo từng nước."""
    table = images.pivot_table(
        index="domain", columns="split", values="image_id", aggfunc="count", fill_value=0
    ).reindex(columns=SPLITS, fill_value=0)
    table.columns = [f"{c}_images" for c in table.columns]
    train = images[images["split"] == "train"]
    table["core_boxes"] = boxes[boxes["is_core"]].groupby("domain").size()
    table["other_boxes"] = boxes[~boxes["is_core"]].groupby("domain").size()
    table = table.fillna({"core_boxes": 0, "other_boxes": 0}).astype(int)
    table["no_core_ratio"] = (train["n_core_boxes"] == 0).groupby(train["domain"]).mean()
    return table


def class_counts(boxes: pd.DataFrame, core_only: bool = True) -> pd.DataFrame:
    """Bảng số box: hàng là nước, cột là class."""
    if core_only:
        boxes = boxes[boxes["is_core"]]
    table = pd.crosstab(boxes["domain"], boxes["label"])
    return table.reindex(columns=CLASSES, fill_value=0) if core_only else table


def image_size_counts(images: pd.DataFrame) -> pd.DataFrame:
    """Số ảnh theo (nước, width, height). Chỉ gồm ảnh có annotation."""
    sized = images.dropna(subset=["img_w", "img_h"])
    return (
        sized.groupby(["domain", "img_w", "img_h"])
        .size()
        .rename("n_images")
        .reset_index()
        .sort_values(["domain", "n_images"], ascending=[True, False], ignore_index=True)
    )


# --------------------------------------------------------------------------------------------
# Làm việc với ảnh
# --------------------------------------------------------------------------------------------
def load_image(path: str | Path) -> Image.Image:
    """Mở ảnh ở chế độ RGB."""
    with Image.open(path) as image:
        return image.convert("RGB")


def sample_images(
    images: pd.DataFrame,
    boxes: pd.DataFrame,
    domain: str | None = None,
    label: str | None = None,
    split: str = "train",
    n: int = 9,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Lấy ngẫu nhiên tối đa `n` ảnh, lọc theo nước và/hoặc ảnh có chứa `label`."""
    selected = images[images["split"] == split]
    if domain is not None:
        selected = selected[selected["domain"] == domain]
    if label is not None:
        ids = boxes.loc[boxes["label"] == label, "image_id"]
        selected = selected[selected["image_id"].isin(ids)]
    return selected.sample(n=min(n, len(selected)), random_state=seed)


def compute_image_stats(
    images: pd.DataFrame, n_per_domain: int | None = 200, seed: int = 42, size: int = 256
) -> pd.DataFrame:
    """Độ sáng, tương phản, độ bão hoà (0..255) trên mẫu ảnh mỗi nước, để so lệch domain.

    Ảnh được thu nhỏ về cạnh dài `size` trước khi tính. `n_per_domain=None` = dùng hết.
    """
    if n_per_domain is not None:
        images = pd.concat(
            group.sample(n=min(n_per_domain, len(group)), random_state=seed)
            for _, group in images.groupby("domain")
        )
    rows = []
    for row in tqdm(images.itertuples(), total=len(images), desc="image stats"):
        with Image.open(row.path) as image:
            image.draft("RGB", (size, size))  # giải mã JPEG lớn nhanh hơn
            image = image.convert("RGB")
            image.thumbnail((size, size))
            gray = np.asarray(image.convert("L"), dtype=np.float32)
            saturation = np.asarray(image.convert("HSV"), dtype=np.float32)[..., 1]
        rows.append(
            (row.domain, row.split, row.image_id, gray.mean(), gray.std(), saturation.mean())
        )
    columns = ["domain", "split", "image_id", "brightness", "contrast", "saturation"]
    return pd.DataFrame(rows, columns=columns)


@app.command()
def main(
    root: Path = RDD2022_DIR,
    cache_dir: Path = INTERIM_DATA_DIR,
    refresh: bool = False,
):
    """Đọc annotation, tạo cache và in bảng tóm tắt."""
    images, boxes = load_annotations(root=root, cache_dir=cache_dir, refresh=refresh)
    logger.info(f"Tóm tắt theo nước:\n{summarize_domains(images, boxes).to_string()}")
    logger.info(f"Số box theo class:\n{class_counts(boxes).to_string()}")
    n_invalid = int((~boxes["is_valid"]).sum())
    logger.success(f"{len(images)} ảnh, {len(boxes)} box ({n_invalid} box lỗi).")


if __name__ == "__main__":
    app()
