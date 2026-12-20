# -*- coding: utf-8 -*-
"""Build deliverables/report.pdf from repository input files.

Run from the repository root: python -m tools.build_final_report
"""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#ffffff"
INK = "#102a43"
TEXT = "#1f2937"
MUTED = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
CARD = "#f8fafc"
EDGE = "#dbe4ee"
PURPLE = "#7c3aed"
LABEL_COLORS = {
    "dress": "#ec4899",
    "trousers": "#2563eb",
    "skirt": "#7c3aed",
    "outerwear": "#d97706",
    "upper_clothing": "#0d9488",
}
CAUSE_COLORS = {
    "Hanging rack hides garment shape": AMBER,
    "Crowded rack or distant view": BLUE,
    "Outerwear missed or confused": RED,
    "Dress vs separates or skirt": PURPLE,
    "Close crop or blurred view": TEAL,
}
SHORT_CAUSE = {
    "Hanging rack hides garment shape": "Hanging rack",
    "Crowded rack or distant view": "Crowded rack",
    "Outerwear missed or confused": "Outerwear missed",
    "Dress vs separates or skirt": "Dress vs separates",
    "Close crop or blurred view": "Close crop/blur",
}

SHOWCASE = [
    ("mall_019", "original_test_data/dress/20261216_203119.jpg", "dress"),
    ("mall_142", "original_test_data/trousers/20261216_202948.jpg", "trousers"),
    ("mall_089", "original_test_data/skirt/20261216_205020.jpg", "skirt"),
    ("mall_060", "original_test_data/outwear/20261216_202731.jpg", "outerwear"),
    ("mall_178", "original_test_data/upper_clothing/20261216_203001.jpg", "upper_clothing"),
    ("mall_005", "original_test_data/dre_tro_out_upp/20261216_204305.jpg", "dress;trousers;outerwear;upper_clothing"),
]

OWN_TEST_ERRORS = [
    ("mall_013", "original_test_data/dre_trou_upp/20261216_212221.jpg", "dress;trousers;upper_clothing", "trousers;upper_clothing", "Hanging rack hides garment shape"),
    ("mall_196", "original_test_data/upper_clothing/20261216_210504.jpg", "upper_clothing", "trousers", "Hanging rack hides garment shape"),
    ("mall_163", "original_test_data/trousers/20261216_212622.jpg", "trousers", "dress;outerwear", "Crowded rack or distant view"),
    ("mall_004", "original_test_data/dre_tro_out_ski_upp/20261216_205728.jpg", "dress;trousers;skirt;outerwear;upper_clothing", "trousers;upper_clothing", "Crowded rack or distant view"),
    ("mall_073", "original_test_data/outwear/20261216_205427.jpg", "outerwear", "upper_clothing", "Outerwear missed or confused"),
    ("mall_041", "original_test_data/out_trou_upp/20261216_203913.jpg", "trousers;outerwear;upper_clothing", "trousers;upper_clothing", "Outerwear missed or confused"),
    ("mall_061", "original_test_data/outwear/20261216_202810.jpg", "outerwear", "trousers;upper_clothing", "Outerwear missed or confused"),
    ("mall_121", "original_test_data/trou_upp/20261216_204529.jpg", "trousers;upper_clothing", "dress", "Dress vs separates or skirt"),
    ("mall_033", "original_test_data/dress/20261216_213931.jpg", "dress", "skirt", "Dress vs separates or skirt"),
    ("mall_002", "original_test_data/dre_ski_upp/20261216_203210.jpg", "dress;skirt;upper_clothing", "trousers;upper_clothing", "Dress vs separates or skirt"),
    ("mall_165", "original_test_data/trousers/20261216_213120.jpg", "trousers", "upper_clothing", "Close crop or blurred view"),
    ("mall_050", "original_test_data/out_trou_upp/20261216_214108.jpg", "trousers;outerwear;upper_clothing", "none", "Close crop or blurred view"),
]

MISSED_LABELS = [
    ("dress", 29, 35),
    ("trousers", 57, 101),
    ("skirt", 26, 29),
    ("outerwear", 64, 66),
    ("upper_clothing", 62, 122),
]


def new_page(figsize):
    fig = plt.figure(figsize=figsize, dpi=160)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, face=CARD, edge=EDGE, radius=1.1, lw=1.0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        zorder=1,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, size=8.6, color=MUTED, weight="bold", ha="left", va="top"):
    ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=ha, va=va)


def wrap_text(ax, x, y, text, width=52, size=10, color=TEXT, weight="normal", leading=1.3, ha="left", va="top"):
    ax.text(
        x,
        y,
        textwrap.fill(text, width=width),
        fontsize=size,
        color=color,
        fontweight=weight,
        linespacing=leading,
        ha=ha,
        va=va,
    )


def wrap_labels(prefix: str, labels: str, width: int = 46) -> str:
    tokens = [token for token in labels.split(";") if token]
    if not tokens:
        return prefix + "none"
    lines = []
    current = prefix
    for token in tokens:
        separator = "" if current == prefix else ";"
        if len(current) + len(separator) + len(token) > width and current != prefix:
            lines.append(current)
            current = prefix + token
        else:
            current += separator + token
    lines.append(current)
    return "\n".join(lines)


def add_image(fig, path, x, y, w, h, border_color=None):
    image_path = Path(path)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    with Image.open(image_path) as handle:
        img = ImageOps.exif_transpose(handle).convert("RGB")
    iw, ih = img.size
    target_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > target_ratio:
        new_w = w
        new_h = w / img_ratio
    else:
        new_h = h
        new_w = h * img_ratio
    left = x + (w - new_w) / 2
    bottom = y + (h - new_h) / 2
    iax = fig.add_axes([left / 100, bottom / 100, new_w / 100, new_h / 100])
    iax.imshow(img)
    iax.axis("off")
    if border_color:
        for spine in iax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(1)


pdf_pages = PdfPages(OUT / "report.pdf", metadata={"CreationDate": None})

# ---------------------------------------------------------------------------
# PAGE 1
# ---------------------------------------------------------------------------

fig, ax = new_page((11.69, 8.27))

label(ax, 4, 97.3, "OPTION A  ·  MULTI-LABEL CLOTHING CLASSIFICATION", size=8.2, color=TEAL)
ax.text(4, 93.4, "Clothing recognition in real mall photos", fontsize=22.5, fontweight="bold", color=INK, va="top")
wrap_text(
    ax,
    4,
    87.4,
    "Five clothing labels. Public fashion photos for training, our own phone photos for a frozen test. "
    "How much does performance drop — and can calibration and abstention make the outputs more reliable?",
    width=112,
    size=9.8,
    color=MUTED,
    va="top",
)
ax.plot([4, 96], [81.0, 81.0], color=EDGE, linewidth=1.2)

# facts strip
card(ax, 4, 73.0, 92, 5.0, face="#f8fbff", edge=EDGE, radius=1.0)
ax.text(
    5.5,
    76.8,
    "Public training data: 4,985 DeepFashion2 images (3,488 train / 748 validation / 749 holdout)  ·  Own test: 229 mall phone photos in 22 folders, frozen and evaluated once",
    fontsize=7.3, color=TEXT, va="top",
)
ax.text(
    5.5,
    74.4,
    "5 labels: dress · trousers · skirt · outerwear · upper_clothing  ·  Models: scratch CNN vs fine-tuned ResNet-18  ·  Final input: V4 full-image letterbox 320×320",
    fontsize=7.3, color=TEXT, va="top",
)

# ---------------------------------------------------------------------------
# left: own test set photos
# ---------------------------------------------------------------------------
label(ax, 4, 71.2, "OUR OWN TEST SET", size=8.4, color=AMBER)
ax.text(4, 68.5, "Real phone photos from test-set-v1.0; true labels shown", fontsize=6.9, color=MUTED, va="top")

cell_w = 11.2
gap_x = 1.1
rows_y = [55.8, 42.8]
for idx, (image_id, rel_path, true_labels) in enumerate(SHOWCASE):
    col = idx % 3
    row = idx // 3
    x = 4 + col * (cell_w + gap_x)
    y = rows_y[row]
    add_image(fig, rel_path, x, y, cell_w, 10.0)
    cap = wrap_labels("", true_labels, width=24)
    ax.text(x, y - 0.9, f"{image_id} · {cap}", fontsize=5.9, color=TEXT, va="top", linespacing=1.12)

# chart: public vs own test macro-F1
chart = fig.add_axes([0.042, 0.085, 0.345, 0.245])
models = ["ResNet-18", "Scratch CNN"]
val = [0.6677, 0.2368]
hold = [0.6732, 0.2336]
phone = [0.2690, 0.1852]
xpos = np.arange(len(models))
w = 0.24
chart_colors = [BLUE, TEAL, AMBER]
for i, (values, c, label_text) in enumerate(zip((val, hold, phone), chart_colors, ("Validation", "Holdout", "Own test"))):
    bars = chart.bar(xpos + (i - 1) * w, values, width=w, color=c, label=label_text, zorder=3)
    for b, v in zip(bars, values):
        chart.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=TEXT)
chart.set_xticks(xpos)
chart.set_xticklabels(models, fontsize=8.4, color=TEXT)
chart.set_ylim(0, 1.05)
chart.set_ylabel("Macro-F1 @ 0.5", fontsize=7.8, color=MUTED)
chart.tick_params(axis="y", labelsize=7.0, colors=MUTED)
chart.tick_params(axis="x", length=0)
chart.grid(axis="y", color=EDGE, linewidth=0.8, zorder=0)
for spine in ["top", "right", "left"]:
    chart.spines[spine].set_visible(False)
chart.spines["bottom"].set_color(EDGE)
chart.legend(fontsize=6.9, frameon=False, ncol=3, loc="upper center", handlelength=1.1, columnspacing=0.8)
chart.set_title("Balanced score across the five labels (3-seed means, threshold 0.5)", fontsize=8.2, color=INK, fontweight="bold", pad=8, loc="left")

# ---------------------------------------------------------------------------
# right: KPI cards + table
# ---------------------------------------------------------------------------
cards = [
    (44.0, 55.3, 25.5, 16.5, "OWN TEST · MACRO-F1 @ 0.5", "0.269", "ResNet-18 vs 0.185 Scratch CNN", "Paired gap +0.084 [0.048, 0.118]", BLUE),
    (70.5, 55.3, 25.5, 16.5, "DOMAIN DROP · RESNET-18", "0.407", "Validation 0.681 → own test 0.274", "95% CI [0.344, 0.463]", RED),
    (44.0, 37.8, 25.5, 16.5, "CALIBRATION · RESNET-18", "0.223 → 0.110", "Own-test ECE after temperature scaling (T = 2.37). Holdout: 0.089 → 0.020.", "Still less calibrated than public data", AMBER),
    (70.5, 37.8, 25.5, 16.5, "SELECTIVE PREDICTION · RESNET-18", "73% accuracy", "Kept: 65% of the 1,145 image-label decisions at confidence ≥ 0.90; all decisions: 68% accuracy.", "Holdout 91% at 84% coverage · rule: ≥80%, conf 0.90", TEAL),
]
for cx, cy, cw, ch, title, big, body, foot, color in cards:
    card(ax, cx, cy, cw, ch)
    ax.add_patch(FancyBboxPatch((cx + 1.6, cy + ch - 1.1), 1.3, 0.9, boxstyle="round,pad=0,rounding_size=0.3", facecolor=color, edgecolor="none", zorder=2))
    label(ax, cx + 4.2, cy + ch - 1.3, title, size=6.8, color=color)
    ax.text(cx + 1.6, cy + ch - 4.7, big, fontsize=17.5, fontweight="bold", color=INK, va="top")
    wrap_text(ax, cx + 1.6, cy + ch - 9.6, body, width=38, size=7.0, color=TEXT, leading=1.2)
    ax.text(cx + 1.6, cy + 1.3, foot, fontsize=6.3, color=MUTED, fontweight="bold", va="bottom")

card(ax, 44.0, 4.9, 52.0, 31.9)
ax.text(45.5, 35.8, "Main result on our own test set", fontsize=10.4, fontweight="bold", color=INK, va="top")
ax.text(45.5, 33.5, "Macro-F1 (mean ± std over 3 seeds), 5 labels, 229 phone photos", fontsize=7.2, color=MUTED, va="top")
table_rows = [
    ("Model", "Threshold 0.5", "Validation-tuned thresholds"),
    ("ResNet-18", "0.269 ± 0.006", "0.316 ± 0.016"),
    ("Scratch CNN", "0.185 ± 0.034", "0.374 ± 0.016"),
]
col_x = [45.5, 59.5, 75.5]
row_y = [29.2, 23.4, 17.6]
for r_idx, row in enumerate(table_rows):
    for c_idx, value in enumerate(row):
        weight = "bold" if r_idx == 0 else "normal"
        size = 8.0 if r_idx == 0 else 9.8
        color = MUTED if r_idx == 0 else INK
        ax.text(col_x[c_idx], row_y[r_idx], value, fontsize=size, color=color, fontweight=weight, va="center")
    if r_idx == 0:
        ax.plot([45.5, 95.0], [26.3, 26.3], color=EDGE, linewidth=1)
    elif r_idx == 1:
        ax.plot([45.5, 95.0], [20.5, 20.5], color="#edf2f7", linewidth=0.8)
wrap_text(
    ax,
    45.5,
    14.2,
    "At 0.5 ResNet-18 wins. With validation-tuned thresholds, scratch CNN scores higher but over-predicts badly "
    "(subset accuracy 0.00, hamming loss ~0.57). Only the threshold 0.5 comparison favours ResNet-18 on macro-F1.",
    width=92,
    size=6.2,
    color=TEXT,
    leading=1.18,
)
wrap_text(
    ax,
    45.5,
    8.9,
    "Relaxed image-level check: a photo counts as correct when at least one predicted label matches a true label. "
    "Primary ResNet-18: 97/229 own test (42.4%) vs 606/749 public holdout (80.9%).",
    width=96,
    size=6.2,
    color=TEAL,
    weight="bold",
    leading=1.18,
)

ax.plot([4, 96], [2.7, 2.7], color=EDGE, linewidth=0.8)
ax.text(
    4,
    1.6,
    "Facts from saved experiment outputs  ·  results/phase4_baselines/v4_report.md  ·  results/evaluation_v4/report.md  ·  results/test_evaluation/report.md  ·  gallery: results/test_evaluation/errors/own_test_error_gallery_12.jpg",
    fontsize=5.9,
    color=MUTED,
    va="bottom",
)

pdf_pages.savefig(fig, dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# PAGE 2
# ---------------------------------------------------------------------------

fig, ax = new_page((11.69, 8.27))
label(ax, 4, 97.3, "OWN TEST ERRORS  ·  RELIABILITY  ·  HYPOTHESES", size=8.2, color=TEAL)
ax.text(4, 93.4, "Own test errors, reliability and what the evidence supports", fontsize=20.5, fontweight="bold", color=INK, va="top")
ax.text(
    4,
    87.9,
    "Calibration and selective prediction on public holdout, checked once on the own test  ·  own-test errors: ResNet-18 seed 123, threshold 0.5",
    fontsize=8.3,
    color=MUTED,
    va="top",
)
ax.plot([4, 96], [82.5, 82.5], color=EDGE, linewidth=1.2)

# panel 1: calibration
label(ax, 4, 80.4, "1  ·  CALIBRATION (H3)", size=8.2, color=BLUE)
add_image(fig, "results/evaluation_v4/figures/reliability_resnet18_seed123_holdout.png", 4.8, 58.2, 23.0, 20.0)
wrap_text(
    ax,
    4,
    56.8,
    "ResNet-18 seed 123: holdout ECE 0.089 → 0.020 after temperature scaling (T = 2.37). "
    "Own test: 0.223 → 0.110, still worse than public data. Scratch: small/mixed changes.",
    width=56,
    size=6.6,
    color=TEXT,
    leading=1.18,
)

# panel 2: selective prediction
label(ax, 32.0, 80.4, "2  ·  SELECTIVE PREDICTION (H4)", size=8.2, color=TEAL)
add_image(fig, "results/evaluation_v4/figures/coverage_accuracy_resnet18_seed123_holdout.png", 32.8, 58.2, 23.0, 20.0)
wrap_text(
    ax,
    32.0,
    56.8,
    "Validation rule: keep ≥ 80% coverage → threshold 0.90. Holdout: 84% coverage, 91% accuracy on kept decisions "
    "(86% all). Own test: 65% of 1,145 label decisions kept, 73% accuracy on kept (68% all).",
    width=56,
    size=6.6,
    color=TEXT,
    leading=1.18,
)

# panel 3: own test error summary
label(ax, 60.5, 80.4, "3  ·  OWN TEST ERRORS (THRESHOLD 0.5)", size=8.2, color=AMBER)
card(ax, 59.8, 49.8, 36.2, 29.2)
ax.text(61.3, 76.9, "190 of 229 own test photos", fontsize=13.2, fontweight="bold", color=INK, va="top")
ax.text(61.3, 72.9, "have at least one wrong label (83.0%)", fontsize=7.6, color=TEXT, va="top")
ax.text(61.3, 69.2, "Missed true positives (FN / positives)", fontsize=6.6, color=MUTED, fontweight="bold", va="top")
row_y0 = 65.8
for idx, (name, fn, pos) in enumerate(MISSED_LABELS):
    y = row_y0 - idx * 3.05
    ax.text(61.3, y, name, fontsize=6.8, color=TEXT, va="center")
    bar_w = 10.2 * fn / pos
    ax.add_patch(FancyBboxPatch((75.0, y - 0.65), 10.2, 1.3, boxstyle="round,pad=0,rounding_size=0.2", facecolor="#edf2f7", edgecolor="none", zorder=2))
    ax.add_patch(FancyBboxPatch((75.0, y - 0.65), bar_w, 1.3, boxstyle="round,pad=0,rounding_size=0.2", facecolor=LABEL_COLORS[name], edgecolor="none", zorder=3))
    ax.text(86.0, y, f"{fn}/{pos}", fontsize=6.6, color=TEXT, fontweight="bold", va="center")
wrap_text(
    ax,
    61.3,
    51.9,
    "12 reviewed errors · 5 causes: hanging rack 2, crowded/distant rack 2, outerwear 3, dress vs separates 3, close crop/blur 2.",
    width=72,
    size=5.7,
    color=MUTED,
    leading=1.08,
)

# ---------------------------------------------------------------------------
# bottom left: 12 own-test error gallery
# ---------------------------------------------------------------------------
ax.text(4, 47.0, "12 own-test errors: true labels (T) → predicted labels (P)", fontsize=9.8, fontweight="bold", color=INK, va="top")
ax.text(4, 44.8, "ResNet-18 seed 123, threshold 0.5 · colour bar = cause", fontsize=6.3, color=MUTED, va="top")
ax.text(4, 43.4, "Full gallery: results/test_evaluation/errors/own_test_error_gallery_12.jpg", fontsize=6.0, color=MUTED, va="top")

gallery_x0 = 4.0
gallery_cell_w = 9.0
gallery_gap_x = 0.78
gallery_rows_y = [31.8, 16.6]
for index, (image_id, rel_path, true_labels, pred_labels, cause) in enumerate(OWN_TEST_ERRORS):
    col = index % 6
    row = index // 6
    x = gallery_x0 + col * (gallery_cell_w + gallery_gap_x)
    y = gallery_rows_y[row]
    add_image(fig, rel_path, x, y, gallery_cell_w, 8.3)
    color = CAUSE_COLORS[cause]
    ax.add_patch(FancyBboxPatch((x, y - 0.55), gallery_cell_w, 0.45, boxstyle="round,pad=0,rounding_size=0.1", facecolor=color, edgecolor="none", zorder=2))
    cap_y = y - 1.1
    ax.text(x, cap_y, f"#{index + 1:02d} {SHORT_CAUSE[cause]}", fontsize=5.0, color=color, fontweight="bold", va="top")
    cap_y -= 0.95
    for prefix, labels in (("T: ", true_labels), ("P: ", pred_labels)):
        text_value = wrap_labels(prefix, labels, width=27)
        ax.text(x, cap_y, text_value, fontsize=4.9, color=INK, va="top", linespacing=1.08)
        cap_y -= (text_value.count("\n") + 1) * 0.90

# ---------------------------------------------------------------------------
# bottom right: hypotheses
# ---------------------------------------------------------------------------
ax.text(64.5, 47.0, "Hypotheses: compliance with the evidence", fontsize=9.6, fontweight="bold", color=INK, va="top")
hyps = [
    ("H1", "Domain drop", "Supported for ResNet-18", "Validation 0.681 → own test 0.274; drop 0.407 [0.344, 0.463]. Scratch drop is small/mixed (0.014–0.084).", "#dcfce7", "#15803d"),
    ("H2", "ResNet-18 > scratch", "Supported at 0.5 only", "Own test 0.269 vs 0.185; paired +0.084 [0.048, 0.118]. Tuned thresholds reverse it: 0.316 vs 0.374.", "#fef3c7", "#b45309"),
    ("H3", "Temperature scaling", "Partly supported", "Holdout ECE 0.089 → 0.020; own test 0.223 → 0.110. Better, but own-test calibration stays worse.", "#dbeafe", "#1d4ed8"),
    ("H4", "Selective prediction", "Supported in direction", "Accepted accuracy rises, coverage falls: holdout 91% at 84%; own test 73% at 65% (68% all).", "#ccfbf1", "#0f766e"),
]
hy = 45.1
for code, name, verdict, detail, bg, fg in hyps:
    card(ax, 64.5, hy - 6.6, 31.5, 6.6, face="#fbfdff", edge=EDGE)
    card(ax, 65.3, hy - 5.2, 4.1, 3.8, face=bg, edge="none", radius=0.8)
    ax.text(67.35, hy - 3.3, code, fontsize=8.0, fontweight="bold", color=fg, ha="center", va="center")
    ax.text(70.2, hy - 1.5, name, fontsize=8.2, fontweight="bold", color=INK, va="top")
    ax.text(95.0, hy - 1.5, verdict, fontsize=6.7, fontweight="bold", color=fg, ha="right", va="top")
    ax.text(70.2, hy - 3.8, textwrap.fill(detail, 68), fontsize=6.0, color=TEXT, va="top", linespacing=1.15)
    hy -= 7.75

# footer sources + AI-use statement (final block)
ax.text(
    4,
    8.9,
    "Every number comes from saved experiment outputs and committed reports  ·  results/evaluation_v4/report.md  ·  results/test_evaluation/report.md  ·  own-test errors: results/test_evaluation/errors/",
    fontsize=5.9,
    color=MUTED,
    va="top",
)
card(ax, 4, 1.3, 92, 6.2, face="#f8fbff", edge=EDGE, radius=0.9)
ax.text(5.5, 6.6, "AI-USE STATEMENT", fontsize=6.4, color=TEAL, fontweight="bold", va="top")
wrap_text(
    ax,
    5.5,
    4.9,
    "Claude (Anthropic) and ChatGPT (OpenAI) were used as AI assistant tools for text generation and spelling correction, documentation preparation, code generation, output analysis, debugging and planning. All suggested code and text were reviewed by us, and all pipeline runs were done by us.",
    width=170,
    size=6.3,
    color=TEXT,
    leading=1.15,
    va="top",
)

pdf_pages.savefig(fig, dpi=200)
plt.close(fig)
pdf_pages.close()
print("wrote", OUT / "report.pdf")
