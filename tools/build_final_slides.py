# -*- coding: utf-8 -*-
"""Build deliverables/slides.pdf from repository input files.

Run from the repository root: python -m tools.build_final_slides
"""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0f172a"
INK = "#102a43"
TEXT = "#1f2937"
MUTED = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
CARD = "#f8fafc"
EDGE = "#dbe4ee"
WHITE = "#ffffff"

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
    ("original_test_data/dress/20261216_203119.jpg"),
    ("original_test_data/trousers/20261216_202948.jpg"),
    ("original_test_data/outwear/20261216_202731.jpg"),
    ("original_test_data/dre_tro_out_upp/20261216_204305.jpg"),
]

SLIDE_ERRORS = [
    ("#01", "original_test_data/dre_trou_upp/20261216_212221.jpg", "dress;trousers;upper_clothing", "trousers;upper_clothing", "Hanging rack hides garment shape"),
    ("#03", "original_test_data/trousers/20261216_212622.jpg", "trousers", "dress;outerwear", "Crowded rack or distant view"),
    ("#05", "original_test_data/outwear/20261216_205427.jpg", "outerwear", "upper_clothing", "Outerwear missed or confused"),
    ("#08", "original_test_data/trou_upp/20261216_204529.jpg", "trousers;upper_clothing", "dress", "Dress vs separates or skirt"),
    ("#09", "original_test_data/dress/20261216_213931.jpg", "dress", "skirt", "Dress vs separates or skirt"),
    ("#11", "original_test_data/trousers/20261216_213120.jpg", "trousers", "upper_clothing", "Close crop or blurred view"),
]


def new_slide(bg=WHITE):
    fig = plt.figure(figsize=(13.333, 7.5), dpi=160)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, face=CARD, edge=EDGE, radius=1.3, lw=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    return patch


def add_image(fig, path, x, y, w, h):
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


def wrap_labels(prefix: str, labels: str, width: int = 26) -> str:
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


pdf = PdfPages(OUT / "slides.pdf", metadata={"CreationDate": None})

# ---------------------------------------------------------------------------
# SLIDE 1 - title
# ---------------------------------------------------------------------------
fig, ax = new_slide(NAVY)
ax.add_patch(Circle((89, 83), 18, color="#13294b", zorder=0))
ax.add_patch(Circle((93, 14), 12, color="#112240", zorder=0))
ax.add_patch(FancyBboxPatch((0, 0), 2.0, 100, boxstyle="square,pad=0", facecolor=TEAL, edgecolor="none", zorder=1))
ax.add_patch(FancyBboxPatch((0, 0), 100, 1.4, boxstyle="square,pad=0", facecolor=BLUE, edgecolor="none", zorder=1))
ax.text(8, 92, "OPTION A  ·  MULTI-LABEL CLOTHING CLASSIFICATION", fontsize=9.2, color="#7dd3fc", fontweight="bold", va="top")
ax.text(8, 76, "Finding Clothes\nin Real Mall Photos", fontsize=38, fontweight="bold", color=WHITE, va="top", linespacing=1.06)
ax.text(8, 50, "A public-data clothing classifier tested on our own smartphone photos.", fontsize=15, color="#cbd5e1", va="top")
card(ax, 8, 24, 51, 18, face="#16233b", edge="#28405f", radius=1.4)
ax.text(11, 38.3, "THE QUESTION", fontsize=8.3, color="#7dd3fc", fontweight="bold", va="top")
ax.text(
    11, 34.0,
    "How much accuracy drops on real mall photos,\nand can calibration + abstention make it reliable?",
    fontsize=13.2, color=WHITE, va="top", linespacing=1.35
)
ax.text(68, 33.0, "2 datasets · 2 models · 3 seeds\n1 frozen own test · 5 labels", fontsize=12.5, color="#93c5fd", va="top", linespacing=1.6)
ax.text(8, 8.5, "Repository docs: README.md   ·   report: deliverables/report.pdf   ·   weights link: README.md", fontsize=8.2, color="#94a3b8", va="bottom")
pdf.savefig(fig, dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# SLIDE 2 - problem & data
# ---------------------------------------------------------------------------
fig, ax = new_slide()
ax.text(5, 94, "WHY THIS IS HARD", fontsize=9, color=TEAL, fontweight="bold", va="top")
ax.text(5, 88.5, "Two very different worlds, five classes, many labels per photo", fontsize=23.5, fontweight="bold", color=INK, va="top")
ax.plot([5, 95], [81, 81], color=EDGE, linewidth=1.2)

# public data card
card(ax, 5, 56, 25, 22.5)
ax.text(7, 75.4, "PUBLIC TRAINING DATA", fontsize=7.8, color=BLUE, fontweight="bold", va="top")
ax.text(7, 70.4, "4,985", fontsize=29, fontweight="bold", color=INK, va="top")
ax.text(7, 61.8, "DeepFashion2 images", fontsize=10.2, color=TEXT, va="top")
ax.text(7, 57.8, "3,488 train · 748 validation · 749 holdout", fontsize=8.2, color=MUTED, va="top")

# own test card
card(ax, 33, 56, 25, 22.5)
ax.text(35, 75.4, "OUR OWN TEST SET", fontsize=7.8, color=AMBER, fontweight="bold", va="top")
ax.text(35, 70.4, "229", fontsize=29, fontweight="bold", color=INK, va="top")
ax.text(35, 61.8, "shopping-mall phone photos", fontsize=10.2, color=TEXT, va="top")
ax.text(35, 57.8, "22 folders · frozen before modelling · evaluated once", fontsize=8.2, color=MUTED, va="top")

# own test photos card
card(ax, 61, 56, 34, 22.5)
ax.text(63, 75.4, "REAL-WORLD VARIETY · PHOTOS FROM OUR TEST SET", fontsize=7.3, color=TEAL, fontweight="bold", va="top")
ax.text(
    63, 71.5,
    "1.37–9.60 MB photos · 1425–4000 × 2252–4000 px\n86 of 229 photos carry 2–5 labels",
    fontsize=8.3, color=TEXT, va="top", linespacing=1.4,
)
tx = 63.4
for rel_path in SHOWCASE:
    add_image(fig, rel_path, tx, 57.2, 7.0, 8.2)
    tx += 7.75

# labels row
ax.text(5, 50.8, "FIVE LABELS — ONE PHOTO CAN HAVE SEVERAL", fontsize=8.2, color=TEAL, fontweight="bold", va="top")
label_info = [
    ("dress", 28.8, "#ec4899"),
    ("trousers", 29.7, BLUE),
    ("skirt", 17.4, PURPLE),
    ("outerwear", 7.0, AMBER),
    ("upper_clothing", 59.0, TEAL),
]
chip_x = 5
for name, prev, color in label_info:
    w = 11.8
    card(ax, chip_x, 42.0, w, 5.6, face=color, edge="none", radius=1.6)
    ax.text(chip_x + w / 2, 44.8, name, color=WHITE, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(chip_x + w / 2, 38.9, f"{prev:.1f}% of train", color=MUTED, fontsize=7.6, ha="center", va="center")
    chip_x += w + 1.3

# imbalance chart
chart = fig.add_axes([0.098, 0.072, 0.36, 0.20])
names = [n for n, _, _ in label_info]
prevs = [p for _, p, _ in label_info]
colors = [c for _, _, c in label_info]
bars = chart.barh(names[::-1], prevs[::-1], color=colors[::-1], height=0.62)
for b, v in zip(bars, prevs[::-1]):
    chart.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", fontsize=7.8, va="center", color=TEXT)
chart.set_xlim(0, 68)
chart.tick_params(axis="x", labelsize=7.0, colors=MUTED)
chart.tick_params(axis="y", labelsize=8.2, colors=TEXT, length=0)
for spine in ["top", "right", "bottom"]:
    chart.spines[spine].set_visible(False)
chart.spines["left"].set_color(EDGE)
chart.grid(axis="x", color=EDGE, linewidth=0.8, zorder=0)
chart.set_title("Train class prevalence: outerwear is rare", fontsize=9.0, color=INK, fontweight="bold", loc="left", pad=8)

card(ax, 55.5, 7.0, 39.5, 25.2)
ax.text(58, 30.6, "THE SHIFT", fontsize=8.0, color=RED, fontweight="bold", va="top")
ax.text(58, 25.7, "Public fashion photos  →  our mall photos", fontsize=13.4, fontweight="bold", color=INK, va="top")
ax.text(
    58, 19.5,
    "Different camera, lighting, background, angle and\ngarment scale. This is the domain shift we measure.\nWe measure the drop on 229 frozen phone photos.",
    fontsize=9.4, color=TEXT, va="top", linespacing=1.5,
)
pdf.savefig(fig, dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# SLIDE 3 - experiment design
# ---------------------------------------------------------------------------
fig, ax = new_slide()
ax.text(5, 94, "EXPERIMENT DESIGN", fontsize=9, color=TEAL, fontweight="bold", va="top")
ax.text(5, 88.5, "Four iterations, two models, three seeds, one frozen own test", fontsize=23.5, fontweight="bold", color=INK, va="top")
ax.plot([5, 95], [81, 81], color=EDGE, linewidth=1.2)

steps = [
    ("1", "PUBLIC PILOT", "4,985 DeepFashion2 images\n3,488 / 748 / 749\ncleaned + audited", BLUE),
    ("2", "TRAIN & COMPARE", "Scratch CNN vs\nfine-tuned ResNet-18\nseeds 42 · 123 · 2026", TEAL),
    ("3", "V4 PREPROCESSING", "Full-image letterbox\n320 × 320, aspect ratio kept\nflip only in training", PURPLE),
    ("4", "EVALUATE", "Thresholds + temperature\nselective prediction\nholdout + own-test error review", AMBER),
    ("5", "OWN FROZEN TEST", "229 mall phone photos\nevaluated once\n190 with ≥ 1 error at 0.5", RED),
]
x = 5
w = 16.4
for i, (num, title, body, color) in enumerate(steps):
    card(ax, x, 50, w, 25)
    ax.add_patch(Circle((x + 4.0, 70.0), 2.2, color=color, zorder=2))
    ax.text(x + 4.0, 70.0, num, color=WHITE, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(x + 1.8, 64.5, title, fontsize=8.2, color=color, fontweight="bold", va="top")
    ax.text(x + 1.8, 59.0, body, fontsize=8.3, color=TEXT, va="top", linespacing=1.5)
    if i < len(steps) - 1:
        ax.text(x + w + 0.4, 61.5, "→", fontsize=15, color=MUTED, va="center", ha="left")
    x += w + 2.1

# iteration strip
card(ax, 5, 19.0, 90, 26.0, face="#f8fbff", edge=EDGE)
ax.text(7.5, 42.0, "WHAT CHANGED ALONG THE WAY (V1 → V4)", fontsize=8.2, color=TEAL, fontweight="bold", va="top")
iterations = [
    ("V1", "Found and documented a crop bug; kept as failed-run evidence."),
    ("V2", "Fixed resize-then-crop; patience 8; ResNet-18 learning rate 0.0003."),
    ("V3", "Clean manifest: removed 15 duplicate rows, corrected 73 labels; re-audited."),
    ("V4", "Full-image letterbox 320×320: ResNet-18 holdout macro-F1 +0.056, every seed higher."),
]
ix = 7.5
for code, text_value in iterations:
    card(ax, ix, 22.0, 20.1, 15.5, face=WHITE, edge=EDGE, radius=1.0)
    ax.text(ix + 1.2, 35.4, code, fontsize=10.5, color=BLUE if code != "V4" else TEAL, fontweight="bold", va="top")
    ax.text(ix + 1.2, 31.6, textwrap.fill(text_value, 29), fontsize=7.2, color=TEXT, va="top", linespacing=1.22)
    ix += 21.1

ax.text(5, 12.5, "HYPOTHESES TESTED", fontsize=8.0, color=MUTED, fontweight="bold", va="top")
hyp_text = "H1 domain drop   ·   H2 fine-tuned ResNet-18 > scratch CNN   ·   H3 temperature scaling improves calibration   ·   H4 selective prediction trades coverage for accuracy"
ax.text(5, 8.2, hyp_text, fontsize=9.2, color=TEXT, va="top")
pdf.savefig(fig, dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# SLIDE 4 - results
# ---------------------------------------------------------------------------
fig, ax = new_slide()
ax.text(5, 94, "RESULTS", fontsize=9, color=TEAL, fontweight="bold", va="top")
ax.text(5, 88.5, "Good on public data — a large drop on our own phone photos", fontsize=23.5, fontweight="bold", color=INK, va="top")
ax.plot([5, 95], [81, 81], color=EDGE, linewidth=1.2)

chart = fig.add_axes([0.05, 0.13, 0.49, 0.60])
models = ["ResNet-18", "Scratch CNN"]
val = [0.6677, 0.2368]
hold = [0.6732, 0.2336]
phone = [0.2690, 0.1852]
xpos = np.arange(len(models))
w = 0.23
for i, (values, c, name) in enumerate(zip((val, hold, phone), (BLUE, TEAL, AMBER), ("Validation", "Holdout", "Own test"))):
    bars = chart.bar(xpos + (i - 1) * w, values, width=w, color=c, label=name, zorder=3)
    for b, v in zip(bars, values):
        chart.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, color=TEXT, fontweight="bold")
chart.set_xticks(xpos)
chart.set_xticklabels(models, fontsize=12, color=TEXT, fontweight="bold")
chart.set_ylim(0, 0.92)
chart.set_ylabel("Macro-F1 @ 0.5", fontsize=10, color=MUTED)
chart.tick_params(axis="y", labelsize=8.5, colors=MUTED)
chart.tick_params(axis="x", length=0)
chart.grid(axis="y", color=EDGE, linewidth=0.9, zorder=0)
for spine in ["top", "right", "left"]:
    chart.spines[spine].set_visible(False)
chart.spines["bottom"].set_color(EDGE)
chart.legend(fontsize=9.2, frameon=False, ncol=3, loc="upper center", handlelength=1.5, columnspacing=1.5)
chart.set_title("Balanced score across the 5 labels (3-seed means)", fontsize=11.5, color=INK, fontweight="bold", loc="left", pad=12)

card(ax, 58, 57, 36, 17.5)
ax.text(60.5, 72.0, "OWN TEST · MACRO-F1 @ 0.5", fontsize=8.0, color=BLUE, fontweight="bold", va="top")
ax.text(60.5, 67.6, "0.269  vs  0.185", fontsize=21, fontweight="bold", color=INK, va="top")
ax.text(60.5, 60.2, "ResNet-18 vs scratch CNN   ·   paired gap +0.084 [0.048, 0.118]", fontsize=8.6, color=TEXT, va="top")

card(ax, 58, 35.5, 36, 18.5)
ax.text(60.5, 51.0, "DOMAIN DROP · RESNET-18", fontsize=8.0, color=RED, fontweight="bold", va="top")
ax.text(60.5, 46.6, "0.407", fontsize=28, fontweight="bold", color=INK, va="top")
ax.text(60.5, 38.8, "Validation 0.681 → own test 0.274   ·   95% CI [0.344, 0.463]", fontsize=8.6, color=TEXT, va="top")

card(ax, 58, 9.5, 36, 22.5, face="#fffaf0", edge="#fde3b3")
ax.text(60.5, 29.2, "RELAXED IMAGE CHECK · AT LEAST ONE LABEL", fontsize=8.0, color=AMBER, fontweight="bold", va="top")
ax.text(
    60.5, 25.2,
    "At image level, a photo counts as correct\nwhen at least one predicted label matches\na true label.\nPrimary ResNet-18: 97/229 own test (42.4%)\nvs 606/749 public holdout (80.9%).\nSeed means: ResNet-18 45.3% vs 80.5%;\nscratch CNN 52.7% vs 58.3%.",
    fontsize=8.0, color=TEXT, va="top", linespacing=1.3
)

ax.text(5, 5.0, "3 seeds × 3-seed means · saved predictions for every number · frozen own test evaluated once", fontsize=7.9, color=MUTED, va="bottom")
pdf.savefig(fig, dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# SLIDE 5 - hypotheses and own-test error analysis
# ---------------------------------------------------------------------------
fig, ax = new_slide()
ax.text(5, 94, "WHAT HOLDS UP — AND WHAT FAILS", fontsize=9, color=TEAL, fontweight="bold", va="top")
ax.text(5, 88.5, "Hypotheses vs evidence, and our own-test failure modes", fontsize=22.5, fontweight="bold", color=INK, va="top")
ax.plot([5, 95], [81, 81], color=EDGE, linewidth=1.2)

hyps = [
    ("H1", "Domain drop", "SUPPORTED (ResNet-18)", "Validation 0.681 → own test 0.274; drop 0.407 [0.344, 0.463]", "#dcfce7", "#15803d"),
    ("H2", "ResNet-18 > scratch", "SUPPORTED AT 0.5 ONLY", "0.269 vs 0.185; paired +0.084 [0.048, 0.118]; tuned 0.316 vs 0.374", "#fef3c7", "#b45309"),
    ("H3", "Temperature scaling", "PARTLY SUPPORTED", "Holdout ECE 0.089 → 0.020; own test ECE 0.223 → 0.110", "#dbeafe", "#1d4ed8"),
    ("H4", "Selective prediction", "SUPPORTED IN DIRECTION", "Holdout 91% at 84% coverage; own test 73% at 65% of label decisions (68% all)", "#ccfbf1", "#0f766e"),
]
y = 71.5
for code, name, verdict, detail, bg, fg in hyps:
    card(ax, 5, y - 10.5, 50, 10.5, face="#fbfdff", edge=EDGE)
    card(ax, 6.3, y - 8.6, 6.0, 6.2, face=bg, edge="none", radius=1.0)
    ax.text(9.3, y - 5.5, code, fontsize=11.2, fontweight="bold", color=fg, ha="center", va="center")
    ax.text(13.8, y - 2.4, name, fontsize=11.0, fontweight="bold", color=INK, va="top")
    ax.text(53.3, y - 2.4, verdict, fontsize=7.6, fontweight="bold", color=fg, ha="right", va="top")
    ax.text(13.8, y - 6.3, textwrap.fill(detail, 66), fontsize=7.9, color=TEXT, va="top", linespacing=1.18)
    y -= 12.2

card(ax, 5, 9.0, 50, 7.8, face=NAVY, edge="none", radius=1.2)
ax.text(
    7.5, 12.9,
    "Frozen own test evaluated once  ·  12 reviewed errors with photos",
    fontsize=8.7, color=WHITE, va="center", linespacing=1.3
)
ax.text(
    7.5, 10.7,
    "All numbers from saved predictions and committed reports  ·  weights link in README",
    fontsize=7.4, color="#cbd5e1", va="center"
)

# right: own-test error analysis
ax.text(60, 79.0, "OWN TEST ERRORS · 12 REVIEWED, 5 CAUSES", fontsize=7.8, color=AMBER, fontweight="bold", va="top")
ax.text(60, 74.8, "190 / 229 test photos", fontsize=16.5, fontweight="bold", color=INK, va="top")
ax.text(60, 70.4, "have at least one wrong label at 0.5 (83.0%)", fontsize=8.2, color=TEXT, va="top")

causes = [
    ("Hanging rack", 2, AMBER),
    ("Crowded/distant rack", 2, BLUE),
    ("Outerwear missed", 3, RED),
    ("Dress vs separates", 3, PURPLE),
    ("Close crop/blur", 2, TEAL),
]
by = 65.8
for name, count, color in causes:
    ax.text(60, by, name, fontsize=7.5, color=TEXT, va="center")
    bar_w = 8.5 * count / 3.0
    ax.add_patch(FancyBboxPatch((79.5, by - 1.05), bar_w, 1.55, boxstyle="round,pad=0,rounding_size=0.35", facecolor=color, edgecolor="none"))
    ax.text(79.8 + bar_w, by - 0.3, str(count), fontsize=7.6, color=color, fontweight="bold", va="center")
    by -= 3.15

# six example error photos
row_photo_y = [34.5, 15.5]
col_x0 = 60.0
col_w = 11.0
col_gap = 0.85
for index, (code, rel_path, true_labels, pred_labels, cause) in enumerate(SLIDE_ERRORS):
    col = index % 3
    row = index // 3
    x = col_x0 + col * (col_w + col_gap)
    y_photo = row_photo_y[row]
    add_image(fig, rel_path, x, y_photo, col_w, 10.0)
    ax.add_patch(FancyBboxPatch((x, y_photo - 0.55), col_w, 0.55, boxstyle="round,pad=0,rounding_size=0.15", facecolor=CAUSE_COLORS[cause], edgecolor="none", zorder=2))
    cap_y = y_photo - 1.1
    ax.text(x, cap_y, f"{code} {SHORT_CAUSE[cause]}", fontsize=6.2, color=CAUSE_COLORS[cause], fontweight="bold", va="top")
    cap_y -= 1.75
    for prefix, labels in (("T: ", true_labels), ("P: ", pred_labels)):
        text_value = wrap_labels(prefix, labels, width=27)
        ax.text(x, cap_y, text_value, fontsize=6.0, color=INK, va="top", linespacing=1.1)
        cap_y -= (text_value.count("\n") + 1) * 1.15

ax.text(60, 4.5, "Full 12-photo gallery: results/test_evaluation/errors/own_test_error_gallery_12.jpg  ·  repo docs: README.md", fontsize=6.7, color=MUTED, va="bottom")
pdf.savefig(fig, dpi=200)
plt.close(fig)

pdf.close()
print("wrote", OUT / "slides.pdf")
