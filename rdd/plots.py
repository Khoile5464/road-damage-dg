"""Biểu đồ phân tích RDD2022.

Mọi hàm nhận DataFrame từ `rdd.dataset` và trả về `matplotlib.figure.Figure`.
Figure đã được đóng khỏi pyplot: đặt lời gọi ở dòng cuối cell để hiện,
hoặc dùng `display(fig)`. Lưu ra file bằng `plots.save(fig, "ten")`.

    from rdd import dataset, plots
    images, boxes = dataset.load_annotations()
    plots.plot_class_counts(boxes)

Chạy CLI để xuất toàn bộ biểu đồ vào `reports/figures/`:

    python -m rdd.plots
"""

from functools import wraps
from pathlib import Path

from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter
import numpy as np
import pandas as pd
import typer

from rdd import dataset
from rdd.config import FIGURES_DIR
from rdd.dataset import CLASS_NAMES, CLASSES, DOMAINS

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CLASS_COLORS = dict(zip(CLASSES, [BLUE, ORANGE, AQUA, YELLOW]))
OTHER_COLOR = "#8a8a8a"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQUENTIAL = LinearSegmentedColormap.from_list("rdd_blue", [SURFACE, BLUE, "#0b2e59"])

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "font.size": 9,
    "legend.frameon": False,
}

app = typer.Typer()


def _styled(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            fig = func(*args, **kwargs)
        plt.close(fig)  # tránh notebook hiện hai lần
        return fig

    return wrapper


def save(fig: Figure, name: str, directory: Path = FIGURES_DIR, dpi: int = 150) -> Path:
    """Lưu figure thành PNG (hoặc đuôi khác nếu `name` có đuôi)."""
    path = Path(directory) / name
    if not path.suffix:
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


# --------------------------------------------------------------------------------------------
# Tiện ích nội bộ
# --------------------------------------------------------------------------------------------
def _domains(df: pd.DataFrame) -> list[str]:
    present = set(df["domain"])
    domains = [d for d in DOMAINS if d in present]
    if not domains:
        raise ValueError("Không có dữ liệu để vẽ (DataFrame rỗng sau khi lọc).")
    return domains


def _core(boxes: pd.DataFrame) -> pd.DataFrame:
    return boxes[boxes["is_core"] & boxes["is_valid"]]


def _grid(n: int, ncols: int = 4, width: float = 3.0, height: float = 2.4, **kwargs):
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width * ncols, height * nrows),
        squeeze=False,
        layout="constrained",
        **kwargs,
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _stacked_barh(table: pd.DataFrame, colors: list[str], title: str, xlabel: str, fmt: str):
    """Thanh ngang xếp chồng, mỗi hàng của `table` là một nước; ghi tổng ở cuối thanh."""
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(table) + 1.4), layout="constrained")
    left = np.zeros(len(table))
    for column, color in zip(table.columns, colors):
        values = table[column].to_numpy(dtype=float)
        ax.barh(
            table.index,
            values,
            left=left,
            height=0.65,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.5,
            label=column,
        )
        left += values
    for y, total in enumerate(left):
        ax.annotate(
            fmt.format(total),
            (total, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=MUTED,
        )
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.1 or 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=len(table.columns))
    return fig


# --------------------------------------------------------------------------------------------
# Thống kê tổng quan
# --------------------------------------------------------------------------------------------
@_styled
def plot_image_counts(images: pd.DataFrame) -> Figure:
    """Số ảnh train/test theo nước."""
    order = _domains(images)
    table = pd.crosstab(images["domain"], images["split"]).reindex(order)
    colors = {"train": BLUE, "test": ORANGE}
    table = table[[c for c in colors if c in table.columns]]
    return _stacked_barh(
        table, [colors[c] for c in table.columns], "Số ảnh theo nước", "ảnh", "{:,.0f}"
    )


@_styled
def plot_class_counts(boxes: pd.DataFrame, normalize: bool = False) -> Figure:
    """Số box (hoặc tỷ lệ, nếu `normalize`) của 4 class theo nước."""
    boxes = _core(boxes)
    table = dataset.class_counts(boxes).reindex(_domains(boxes))
    if normalize:
        table = table.div(table.sum(axis=1), axis=0) * 100
    table.columns = [f"{c} {CLASS_NAMES[c]}" for c in table.columns]
    title = "Tỷ lệ class theo nước" if normalize else "Số box theo class và nước"
    fig = _stacked_barh(
        table,
        list(CLASS_COLORS.values()),
        title,
        "% box" if normalize else "box",
        "{:.0f}%" if normalize else "{:,.0f}",
    )
    return fig


@_styled
def plot_label_counts(boxes: pd.DataFrame) -> Figure:
    """Mọi nhãn có trong annotation, kể cả nhãn ngoài 4 class chính."""
    counts = boxes["label"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(counts) + 1.2), layout="constrained")
    colors = [BLUE if label in CLASSES else OTHER_COLOR for label in counts.index]
    bars = ax.barh(counts.index, counts.to_numpy(), height=0.65, color=colors)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=4, color=MUTED)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.12)
    ax.set_xlabel("box")
    ax.set_title("Số box theo nhãn", loc="left")
    ax.legend(
        handles=[Patch(color=BLUE, label="4 class chính"), Patch(color=OTHER_COLOR, label="khác")],
        loc="lower right",
    )
    return fig


@_styled
def plot_background_ratio(images: pd.DataFrame) -> Figure:
    """Tỷ lệ ảnh train không có box nào thuộc 4 class chính."""
    train = images[images["split"] == "train"]
    order = _domains(train)
    empty = train["n_boxes"] == 0
    other_only = (train["n_boxes"] > 0) & (train["n_core_boxes"] == 0)
    table = pd.DataFrame(
        {
            "không có box": empty.astype(float).groupby(train["domain"]).mean(),
            "chỉ có nhãn khác": other_only.astype(float).groupby(train["domain"]).mean(),
        }
    ).reindex(order)
    return _stacked_barh(
        table * 100,
        [BLUE, ORANGE],
        "Ảnh train không có D00–D40",
        "% ảnh train",
        "{:.0f}%",
    )


@_styled
def plot_boxes_per_image(images: pd.DataFrame, max_boxes: int = 10) -> Figure:
    """Phân bố số box 4 class trên mỗi ảnh train; cột cuối gộp `>= max_boxes`."""
    train = images[images["split"] == "train"]
    order = _domains(train)
    fig, axes = _grid(len(order), sharex=True, sharey=True)
    x = np.arange(max_boxes + 1)
    for ax, domain in zip(axes, order):
        values = train.loc[train["domain"] == domain, "n_core_boxes"].astype(int)
        share = np.bincount(values.clip(upper=max_boxes), minlength=max_boxes + 1) / len(values)
        ax.bar(x, share * 100, width=0.8, color=BLUE)
        ax.set_title(domain)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x[::2])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{max_boxes}+" if v == max_boxes else f"{v:.0f}")
        )
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.tick_params(labelbottom=True)
    fig.suptitle("Số box (D00–D40) trên mỗi ảnh train")
    return fig


# --------------------------------------------------------------------------------------------
# Hình học bounding box
# --------------------------------------------------------------------------------------------
@_styled
def plot_box_sizes(boxes: pd.DataFrame, input_size: int = 640) -> Figure:
    """Cạnh quy đổi `sqrt(w*h)` của box sau khi resize cạnh dài ảnh về `input_size`.

    Hai vạch 32 px và 96 px là ngưỡng small/medium/large theo kiểu COCO.
    """
    boxes = _core(boxes)
    order = _domains(boxes)
    scale = input_size / boxes[["img_w", "img_h"]].max(axis=1)
    side = np.sqrt(boxes["box_w"] * boxes["box_h"]) * scale
    low, high = max(side.min(), 1), max(side.max(), 128)
    bins = np.geomspace(low, high, 40)

    fig, axes = _grid(len(order), sharex=True)
    for ax, domain in zip(axes, order):
        values = side[boxes["domain"] == domain]
        ax.hist(values, bins=bins, color=BLUE, weights=np.full(len(values), 100 / len(values)))
        for threshold in (32, 96):
            ax.axvline(threshold, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ticks = [t for t in (4, 8, 16, 32, 96, 256, 640) if low <= t <= high]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelbottom=True)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        small = (values < 32).mean() * 100
        ax.set_title(f"{domain}\nnhỏ (<32 px): {small:.0f}%")
    fig.suptitle(f"Kích thước box khi cạnh dài ảnh = {input_size} px (trục log)")
    return fig


@_styled
def plot_box_aspect(boxes: pd.DataFrame) -> Figure:
    """Phân bố tỷ lệ rộng/cao của box theo class (trục log)."""
    boxes = _core(boxes)
    classes = [c for c in CLASSES if c in set(boxes["label"])]
    if not classes:
        raise ValueError("Không có box thuộc 4 class chính.")
    fig, axes = _grid(len(classes), sharex=True)
    bins = np.geomspace(1 / 32, 32, 41)
    ticks = [1 / 16, 1 / 4, 1, 4, 16]
    for ax, label in zip(axes, classes):
        values = boxes.loc[boxes["label"] == label, "aspect"].clip(1 / 32, 32)
        ax.hist(
            values,
            bins=bins,
            color=CLASS_COLORS[label],
            weights=np.full(len(values), 100 / len(values)),
        )
        ax.axvline(1, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_xticks(ticks, ["1/16", "1/4", "1", "4", "16"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_title(f"{label} {CLASS_NAMES[label]}")
        ax.set_xlabel("rộng / cao")
    fig.suptitle("Hình dạng box theo class")
    return fig


@_styled
def plot_box_heatmap(boxes: pd.DataFrame, by: str = "domain", bins: int = 40) -> Figure:
    """Vị trí tâm box trong ảnh, chia ô theo `by` ("domain" hoặc "label").

    Mỗi ô có thang màu riêng: so hình dạng phân bố, không so số lượng giữa các ô.
    """
    if by not in ("domain", "label"):
        raise ValueError('by phải là "domain" hoặc "label"')
    boxes = _core(boxes)
    keys = _domains(boxes) if by == "domain" else [c for c in CLASSES if c in set(boxes[by])]
    fig, axes = _grid(len(keys), height=3.0)
    for ax, key in zip(axes, keys):
        group = boxes[boxes[by] == key]
        ax.hist2d(group["cx"], group["cy"], bins=bins, range=[[0, 1], [0, 1]], cmap=SEQUENTIAL)
        ax.set_title(f"{key} (n={len(group):,})")
        ax.set_aspect("equal")
        ax.invert_yaxis()  # gốc toạ độ ở góc trên trái như ảnh
        ax.grid(False)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
    fig.suptitle("Mật độ tâm box (toạ độ chuẩn hoá; đậm = nhiều)")
    return fig


# --------------------------------------------------------------------------------------------
# Lệch domain về ảnh
# --------------------------------------------------------------------------------------------
@_styled
def plot_image_stats(stats: pd.DataFrame) -> Figure:
    """Boxplot độ sáng/tương phản/bão hoà theo nước, từ `dataset.compute_image_stats`."""
    order = _domains(stats)
    metrics = {"brightness": "Độ sáng", "contrast": "Tương phản", "saturation": "Độ bão hoà"}
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 0.4 * len(order) + 1.4), sharey=True, layout="constrained"
    )
    for ax, (column, title) in zip(axes, metrics.items()):
        ax.boxplot(
            [stats.loc[stats["domain"] == d, column] for d in order],
            orientation="horizontal",
            tick_labels=order,
            widths=0.6,
            patch_artist=True,
            boxprops={"facecolor": BLUE, "edgecolor": BLUE, "alpha": 0.55},
            medianprops={"color": TEXT, "linewidth": 1.5},
            whiskerprops={"color": MUTED},
            capprops={"color": MUTED},
            flierprops={"marker": ".", "markersize": 3, "markeredgecolor": MUTED},
        )
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    return fig


# --------------------------------------------------------------------------------------------
# Xem ảnh
# --------------------------------------------------------------------------------------------
def _draw_image(ax, row: pd.Series, boxes: pd.DataFrame, core_only: bool) -> None:
    image = dataset.load_image(row["path"])
    ax.imshow(image)
    ax.set_axis_off()
    own = boxes[(boxes["domain"] == row["domain"]) & (boxes["image_id"] == row["image_id"])]
    if core_only:
        own = own[own["is_core"]]
    for box in own.itertuples():
        color = CLASS_COLORS.get(box.label, OTHER_COLOR)
        ax.add_patch(
            Rectangle(
                (box.xmin, box.ymin), box.box_w, box.box_h, fill=False, edgecolor=color, lw=2
            )
        )
        ax.text(
            box.xmin,
            box.ymin,
            box.label,
            color=TEXT,
            fontsize=8,
            va="bottom",
            clip_on=True,
            bbox={"facecolor": SURFACE, "edgecolor": color, "linewidth": 1.5, "pad": 1},
        )
    ax.set_title(row["image_id"], fontsize=9)


@_styled
def show_image(
    images: pd.DataFrame,
    boxes: pd.DataFrame,
    image_id: str,
    core_only: bool = False,
    size: float = 8,
) -> Figure:
    """Hiện một ảnh theo `image_id` kèm bounding box."""
    match = images[images["image_id"] == image_id]
    if match.empty:
        raise ValueError(f"Không có ảnh {image_id!r} trong DataFrame images")
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    _draw_image(ax, match.iloc[0], boxes, core_only)
    return fig


@_styled
def show_samples(
    images: pd.DataFrame,
    boxes: pd.DataFrame,
    domain: str | None = None,
    label: str | None = None,
    split: str = "train",
    n: int = 9,
    ncols: int = 3,
    seed: int | None = 42,
    core_only: bool = False,
) -> Figure:
    """Lưới ảnh ngẫu nhiên kèm box. Lọc theo `domain`, `label`; `seed=None` để đổi mỗi lần."""
    sample = dataset.sample_images(images, boxes, domain, label, split, n, seed)
    if sample.empty:
        raise ValueError("Không có ảnh nào khớp điều kiện lọc.")
    fig, axes = _grid(len(sample), ncols=ncols, width=4.0, height=4.0)
    for ax, (_, row) in zip(axes, sample.iterrows()):
        _draw_image(ax, row, boxes, core_only)
    parts = [domain or "mọi nước", label, split]
    fig.suptitle(" · ".join(p for p in parts if p))
    return fig


@app.command()
def main(
    output_dir: Path = FIGURES_DIR,
    refresh: bool = False,
    stats_per_domain: int = 200,
):
    """Xuất toàn bộ biểu đồ phân tích ra `output_dir`."""
    images, boxes = dataset.load_annotations(refresh=refresh)
    stats = dataset.compute_image_stats(images, n_per_domain=stats_per_domain)
    figures = {
        "image_counts": plot_image_counts(images),
        "class_counts": plot_class_counts(boxes),
        "class_ratio": plot_class_counts(boxes, normalize=True),
        "label_counts": plot_label_counts(boxes),
        "background_ratio": plot_background_ratio(images),
        "boxes_per_image": plot_boxes_per_image(images),
        "box_sizes": plot_box_sizes(boxes),
        "box_aspect": plot_box_aspect(boxes),
        "box_heatmap_domain": plot_box_heatmap(boxes),
        "box_heatmap_class": plot_box_heatmap(boxes, by="label"),
        "image_stats": plot_image_stats(stats),
        "samples": show_samples(images, boxes),
    }
    for name, fig in figures.items():
        save(fig, name, output_dir)
    logger.success(f"Đã lưu {len(figures)} biểu đồ vào {output_dir}")


if __name__ == "__main__":
    app()
