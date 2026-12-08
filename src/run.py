"""Run the image interpolation experiments on the bundled photos."""

import argparse
import csv
import os
from pathlib import Path
import zlib

# These operations solve many tiny systems, not one big threaded matrix.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from interpolation import restore, scores

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
METHODS = ("nearest", "bilinear", "rbf")
LABELS = ("Nearest neighbor", "Bilinear", "RBF")
RATIOS = tuple(range(10, 100, 10))
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(path, max_side):
    with Image.open(path) as src:
        result = ImageOps.exif_transpose(src).convert("RGB")
        if max_side:
            result.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(result)


def line_mask(shape, rng):
    """Draw five seeded, irregular strokes with a scale-dependent width."""
    h, w = shape
    canvas = Image.new("L", (w, h), 0)
    pen = ImageDraw.Draw(canvas)
    short = min(h, w)
    for _ in range(5):
        x, y = rng.uniform(0.13, 0.87, 2) * [w - 1, h - 1]
        ang = rng.uniform(0, 2 * np.pi)
        length = max(1.0, rng.uniform(0.3, 0.8) * short)
        bend = rng.uniform(-0.11, 0.11) * length
        dx, dy = np.cos(ang), np.sin(ang)
        points = [(round(x - length * dx / 2), round(y - length * dy / 2)),
                  (round(x - bend * dy), round(y + bend * dx)),
                  (round(x + length * dx / 2), round(y + length * dy / 2))]
        pen.line(points, fill=255, width=max(1, round(rng.uniform(0.008, 0.019) * short)), joint="curve")
    result = np.asarray(canvas) > 0
    if result.all():
        result = result.copy()
        result[0, 0] = False
    return result


def random_masks(shape, rng):
    """Exact rounded counts, nested masks, generated from one random ordering."""
    total = shape[0] * shape[1]
    if total < 2:
        raise ValueError("Random corruption requires at least two pixels")
    rank = rng.permutation(total).reshape(shape)
    for percent in RATIOS:
        count = min(total - 1, (total * percent + 50) // 100)
        yield percent, rank < count


def save_png(path, pixels):
    Image.fromarray(pixels).save(path)


def save_sheet(path, panels):
    # Use a consistent display size while retaining separate lossless PNGs.
    size = (384, 310)
    gap, label = 8, 24
    cell = (size[0] + gap, size[1] + label + gap)
    sheet = Image.new("RGB", (3 * cell[0] + gap, 2 * cell[1] + gap), "#f4f4f5")
    draw = ImageDraw.Draw(sheet)
    for i, (title, data) in enumerate(panels):
        x, y = gap + (i % 3) * cell[0], gap + (i // 3) * cell[1]
        tile = Image.fromarray(data).convert("RGB")
        tile.thumbnail(size, Image.Resampling.LANCZOS)
        draw.text((x + 4, y + 5), title, fill="#14213d")
        sheet.paste(tile, (x + (size[0] - tile.width) // 2, y + label))
    sheet.save(path)


def save_condition(folder, original, mask, damaged, outputs, comparison=False):
    folder.mkdir(parents=True, exist_ok=True)
    mask_pixels = mask.astype(np.uint8) * 255
    save_png(folder / "mask.png", mask_pixels)
    save_png(folder / "damaged.png", damaged)
    for kind, result in outputs.items():
        save_png(folder / (kind + ".png"), result)
    if comparison:
        save_sheet(folder / "comparison.png",
                   [("Original", original), ("Damaged", damaged), ("Mask (white: missing)", mask_pixels)]
                   + [(label, outputs[kind]) for kind, label in zip(METHODS, LABELS)])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_scores(path, rows, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#2069aa", "#d16a22", "#258061")
    markers = ("o", "s", "^")
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.3), constrained_layout=True)
    for ax, field, axis in zip(axes, ("ssim", "l2"), ("SSIM", "L2 distance (RGB 0-255)")):
        for method, label, color, marker in zip(METHODS, LABELS, colors, markers):
            subset = [row for row in rows if row["method"] == method]
            ax.plot([row["percent"] for row in subset], [row[field] for row in subset],
                    label=label, color=color, marker=marker, linewidth=1.7, markersize=4)
        ax.set(xlabel="Missing pixels (%)", ylabel=axis, xticks=RATIOS)
        ax.grid(True, alpha=0.23)
        ax.legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def line_task(output_dir, stem, original, rng, neighbors):
    mask = line_mask(original.shape[:2], rng)
    damaged = original.copy()
    damaged[mask] = 0
    outputs = restore(damaged, mask, neighbors)
    folder = output_dir / "task1_lines" / stem
    save_condition(folder, original, mask, damaged, outputs, comparison=True)
    save_png(folder / "original.png", original)


def missing_task(output_dir, filename, original, rng, neighbors):
    root = output_dir / "task2_random_missing" / Path(filename).stem
    rows = []
    for pct, mask in random_masks(original.shape[:2], rng):
        print(f"  {pct}%: {np.count_nonzero(mask)} / {mask.size} pixels", flush=True)
        damaged = original.copy()
        damaged[mask] = 0
        outputs = restore(damaged, mask, neighbors)
        save_condition(root / f"{pct:02d}pct", original, mask, damaged, outputs,
                       comparison=pct in (10, 50, 90))
        for method, result in outputs.items():
            ssim, l2 = scores(original, result)
            rows.append({"image": filename, "percent": pct, "method": method,
                         "missing_pixels": int(mask.sum()), "total_pixels": mask.size,
                         "ssim": ssim, "l2": l2})
    save_png(root / "original.png", original)
    write_csv(root / "metrics.csv", rows)
    plot_scores(root / "metrics.png", rows, "Random missing pixels: " + Path(filename).stem)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("lines", "missing"))
    parser.add_argument("--image", metavar="FILENAME", help="select an exact filename in originals")
    parser.add_argument("--output-dir", type=Path, default=IMAGES / "results",
                        help="output directory (default: images/results in the project)")
    parser.add_argument("--seed", default=20261203, type=int)
    parser.add_argument("--max-side", default=0, type=int, help="processing resolution cap (default: original size)")
    parser.add_argument("--rbf-neighbors", default=12, type=int)
    args = parser.parse_args()
    if args.max_side < 0 or args.seed < 0 or args.rbf_neighbors < 1:
        parser.error("seed and max-side must be nonnegative; rbf-neighbors must be positive")
    if args.max_side == 1:
        parser.error("max-side must be 0 or at least 2")
    paths = sorted(p for p in (IMAGES / "originals").iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file())
    if args.image:
        paths = [p for p in paths if p.name == args.image]
    if not paths:
        parser.error("no matching original images")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        parser.error("original image basenames must be unique")
    rows = []
    output = args.output_dir / "single_image" if args.image else args.output_dir
    for path in paths:
        image = load_image(path, args.max_side)
        h, w = image.shape[:2]
        print(f"[{args.task}] {path.name}: {w}x{h}", flush=True)
        seed = np.random.SeedSequence([args.seed, zlib.crc32(path.name.encode("utf-8")),
                                       1 if args.task == "lines" else 2])
        rng = np.random.default_rng(seed)
        if args.task == "lines":
            line_task(output, path.stem, image, rng, args.rbf_neighbors)
        else:
            rows.extend(missing_task(output, path.name, image, rng, args.rbf_neighbors))
    if args.task == "missing" and not args.image:
        summary = output / "task2_random_missing"
        write_csv(summary / "all_metrics.csv", rows)
        groups = []
        for pct in RATIOS:
            for method in METHODS:
                subset = [r for r in rows if r["percent"] == pct and r["method"] == method]
                groups.append({"percent": pct, "method": method, "image_count": len(subset),
                               "ssim": float(np.mean([r["ssim"] for r in subset])),
                               "l2": float(np.mean([r["l2"] for r in subset]))})
        write_csv(summary / "mean_metrics.csv", groups)
        plot_scores(summary / "mean_metrics.png", groups,
                    f"Mean across {len(paths)} images (each image weighted equally)")


if __name__ == "__main__":
    main()
