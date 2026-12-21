"""每个 epoch 把 loss/MAE 写入 CSV，训练结束画两张 SVG 曲线。"""

from __future__ import annotations

import csv
import html
from pathlib import Path

# train + 四个 IS2RE 验证集
_LINE_COLORS = {
    "train": "#2563eb",
    "val_id": "#16a34a",
    "val_ood_ads": "#dc2626",
    "val_ood_cat": "#d97706",
    "val_ood_both": "#7c3aed",
    "val": "#16a34a",
}


def _as_float(logs: dict, key: str) -> float | None:
    v = logs.get(key)
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu()
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def collect_epoch_row(epoch: int, logs: dict, val_set_names: list[str]) -> dict:
    """从 Lightning callback_metrics 抽一行（训练集 + 各验证集）。"""
    row: dict = {
        "epoch": int(epoch),
        "train_loss": _as_float(logs, "train/loss_epoch"),
        "train_mae": _as_float(logs, "train/mae_epoch"),
        "train_mae_geo": _as_float(logs, "train/mae_geo_epoch"),
        "train_ewt_0.1": _as_float(logs, "train/ewt_0.1_epoch"),
        "train_ewt_0.5": _as_float(logs, "train/ewt_0.5_epoch"),
        "train_text_delta_abs": _as_float(logs, "train/text_delta_abs_epoch"),
        "train_gate_alpha": _as_float(logs, "train/gate_alpha_epoch"),
        "val_mae_mean": _as_float(logs, "val/mae_mean"),
        "val_mae_geo_mean": _as_float(logs, "val/mae_geo_mean"),
    }
    names = val_set_names or ["val"]
    for name in names:
        prefix = f"val/{name}" if val_set_names else "val"
        col = name
        row[f"{col}_loss"] = _as_float(logs, f"{prefix}/loss")
        row[f"{col}_mae"] = _as_float(logs, f"{prefix}/mae")
        row[f"{col}_mae_geo"] = _as_float(logs, f"{prefix}/mae_geo")
        row[f"{col}_ewt_0.1"] = _as_float(logs, f"{prefix}/ewt_0.1")
        row[f"{col}_ewt_0.5"] = _as_float(logs, f"{prefix}/ewt_0.5")
        row[f"{col}_text_delta_abs"] = _as_float(logs, f"{prefix}/text_delta_abs")
    return row


def csv_fieldnames(val_set_names: list[str]) -> list[str]:
    names = val_set_names or ["val"]
    fields = [
        "epoch",
        "train_loss", "train_mae", "train_mae_geo",
        "train_ewt_0.1", "train_ewt_0.5",
        "train_text_delta_abs", "train_gate_alpha",
        "val_mae_mean", "val_mae_geo_mean",
    ]
    for name in names:
        fields += [
            f"{name}_loss", f"{name}_mae", f"{name}_mae_geo",
            f"{name}_ewt_0.1", f"{name}_ewt_0.5", f"{name}_text_delta_abs",
        ]
    return fields


def write_metrics_csv(
    path: str | Path,
    rows: list[dict],
    val_set_names: list[str],
) -> None:
    path = Path(path)
    fields = csv_fieldnames(val_set_names)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for k in fields:
                v = row.get(k)
                if v is None:
                    out[k] = ""
                elif k == "epoch":
                    out[k] = int(v)
                else:
                    out[k] = f"{float(v):.6f}"
            writer.writerow(out)


def _series_points(rows: list[dict], y_key: str) -> list[tuple[float, float]]:
    pts = []
    for row in rows:
        x = row.get("epoch")
        y = row.get(y_key)
        if x is None or y is None:
            continue
        pts.append((float(x), float(y)))
    return pts


def _svg_polyline(points: list[tuple[float, float]], x0, y0, x1, y1, xmin, xmax, ymin, ymax) -> str:
    if len(points) < 2 or xmax <= xmin or ymax <= ymin:
        return ""
    w = x1 - x0
    h = y1 - y0
    coords = []
    for x, y in points:
        px = x0 + (x - xmin) / (xmax - xmin) * w
        py = y1 - (y - ymin) / (ymax - ymin) * h
        coords.append(f"{px:.1f},{py:.1f}")
    return " ".join(coords)


def write_curve_svg(
    path: str | Path,
    title: str,
    ylabel: str,
    rows: list[dict],
    series: list[tuple[str, str]],
    best_epoch: int | None = None,
) -> None:
    """series: [(legend, column_name), ...]"""
    named = []
    all_y = []
    all_x = []
    for legend, col in series:
        pts = _series_points(rows, col)
        named.append((legend, col, pts))
        for x, y in pts:
            all_x.append(x)
            all_y.append(y)
    if not all_x or not all_y:
        return

    xmin, xmax = min(all_x), max(all_x)
    if xmin == xmax:
        xmax = xmin + 1
    ymin, ymax = min(all_y), max(all_y)
    pad = (ymax - ymin) * 0.08 if ymax > ymin else 0.05
    ymin, ymax = ymin - pad, ymax + pad

    width, height = 960, 540
    left, right, top, bottom = 72, 200, 48, 56
    x0, y0, x1, y1 = left, top, width - right, height - bottom

    n_ticks = 6
    y_ticks = [ymin + i * (ymax - ymin) / (n_ticks - 1) for i in range(n_ticks)]
    x_span = xmax - xmin
    x_ticks = [xmin + i * x_span / max(1, min(8, int(x_span))) for i in range(int(x_span) + 1)]
    if len(x_ticks) > 12:
        step = max(1, int(round(x_span / 10)))
        x_ticks = list(range(int(xmin), int(xmax) + 1, step))
        if x_ticks[-1] != int(xmax):
            x_ticks.append(int(xmax))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.0f}" y="28" text-anchor="middle" font-size="16" '
        f'font-family="DejaVu Sans, Arial, sans-serif" fill="#111827">{html.escape(title)}</text>',
        f'<text x="20" y="{(y0+y1)/2:.0f}" text-anchor="middle" font-size="13" '
        f'font-family="DejaVu Sans, Arial, sans-serif" fill="#374151" '
        f'transform="rotate(-90 20 {(y0+y1)/2:.0f})">{html.escape(ylabel)}</text>',
        f'<text x="{(x0+x1)/2:.0f}" y="{height-16}" text-anchor="middle" font-size="13" '
        f'font-family="DejaVu Sans, Arial, sans-serif" fill="#374151">epoch</text>',
        f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="#fafafa" stroke="#e5e7eb"/>',
    ]

    for yt in y_ticks:
        py = y1 - (yt - ymin) / (ymax - ymin) * (y1 - y0)
        parts.append(
            f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x0-8}" y="{py+4:.1f}" text-anchor="end" font-size="11" '
            f'font-family="DejaVu Sans, Arial, sans-serif" fill="#6b7280">{yt:.3f}</text>'
        )
    for xt in x_ticks:
        px = x0 + (xt - xmin) / (xmax - xmin) * (x1 - x0)
        parts.append(
            f'<text x="{px:.1f}" y="{y1+18}" text-anchor="middle" font-size="11" '
            f'font-family="DejaVu Sans, Arial, sans-serif" fill="#6b7280">{int(xt)}</text>'
        )

    if best_epoch is not None and xmin <= best_epoch <= xmax:
        bx = x0 + (best_epoch - xmin) / (xmax - xmin) * (x1 - x0)
        parts.append(
            f'<line x1="{bx:.1f}" y1="{y0}" x2="{bx:.1f}" y2="{y1}" '
            f'stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4 4"/>'
        )

    legend_y = y0 + 8
    for legend, _col, pts in named:
        color = _LINE_COLORS.get(legend, "#111827")
        poly = _svg_polyline(pts, x0, y0, x1, y1, xmin, xmax, ymin, ymax)
        if poly:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{poly}"/>'
            )
        parts.append(
            f'<rect x="{x1+16}" y="{legend_y}" width="14" height="3" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x1+36}" y="{legend_y+6}" font-size="12" '
            f'font-family="DejaVu Sans, Arial, sans-serif" fill="#111827">'
            f'{html.escape(legend)}</text>'
        )
        legend_y += 22

    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def write_epoch_artifacts(
    log_dir: str | Path,
    rows: list[dict],
    val_set_names: list[str],
    best_epoch: int | None = None,
) -> None:
    """写出 metrics.csv、loss.svg、mae.svg。"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(log_dir / "metrics.csv", rows, val_set_names)

    names = val_set_names or ["val"]
    loss_series = [("train", "train_loss")] + [(n, f"{n}_loss") for n in names]
    mae_series = [("train", "train_mae")] + [(n, f"{n}_mae") for n in names]
    write_curve_svg(
        log_dir / "loss.svg",
        title="Loss vs epoch",
        ylabel="loss",
        rows=rows,
        series=loss_series,
        best_epoch=best_epoch,
    )
    write_curve_svg(
        log_dir / "mae.svg",
        title="MAE vs epoch",
        ylabel="MAE (eV)",
        rows=rows,
        series=mae_series,
        best_epoch=best_epoch,
    )
