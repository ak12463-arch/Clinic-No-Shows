"""
Builds slides.pdf (title + 2 slides) from results/summary.json.
Run analysis.py first, then:
    python build_slides.py --name "Your Name" --repo "https://github.com/you/clinic-no-shows"
"""
import argparse
import json
from pathlib import Path

from reportlab.lib.colors import HexColor, black
from reportlab.pdfgen import canvas

HERE = Path(__file__).parent
RES = HERE / "results"

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="Ananya Katta")
ap.add_argument("--repo", default="https://github.com/ak12463-arch/clinic-no-shows")
args = ap.parse_args()

S = json.loads((RES / "summary.json").read_text())
b, v = S["test"]["baseline"], S["test"]["v1"]
vb, vv = S["value"]["baseline"], S["value"]["v1"]
D, E = S["decisions"]["D"], S["decisions"]["E"]

W, H = 960, 540
GRAY, LINE = HexColor("#595959"), HexColor("#999999")
F, FB = "Helvetica", "Helvetica-Bold"


def money(x, sign=False, dec=0):
    s = f"${abs(x):,.{dec}f}"
    return "-" + s if x < 0 else ("+" + s if sign and x > 0 else s)


def pct(x):
    return f"{x:.0%}"


def text(c, s, x, y, size, font=F, color=black):
    c.setFont(font, size); c.setFillColor(color); c.drawString(x, y, s)


def table(c, x, y_top, col_w, row_h, rows, size=12, bold_cells=()):
    """Plain grid table; first row is the header. bold_cells: set of (row, col)."""
    n_r = len(rows)
    tot_w = sum(col_w)
    c.setStrokeColor(LINE); c.setLineWidth(0.8)
    for i in range(n_r + 1):
        c.line(x, y_top - i * row_h, x + tot_w, y_top - i * row_h)
    cx = x
    for w in col_w + [0]:
        c.line(cx, y_top, cx, y_top - n_r * row_h); cx += w
    for i, row in enumerate(rows):
        cx = x
        for j, cell in enumerate(row):
            c.setFillColor(black)
            c.setFont(FB if (i, j) in bold_cells else F, size)
            c.drawString(cx + 7, y_top - i * row_h - row_h / 2 - size / 3, cell)
            cx += col_w[j]


c = canvas.Canvas(str(HERE / "slides.pdf"), pagesize=(W, H))
c.setTitle("Clinic no-shows: should the clinic overbook this slot?")

# ------------------------------------------------------------------ title
c.setFont(F, 40); c.setFillColor(black)
c.drawCentredString(W / 2, 300, f"{args.name}: Clinic No-Shows")
c.setFont(F, 20); c.setFillColor(GRAY)
c.drawCentredString(W / 2, 250, args.repo)
w = c.stringWidth(args.repo, F, 20)
c.linkURL(args.repo, (W / 2 - w / 2, 244, W / 2 + w / 2, 268))
c.showPage()

# ------------------------------------------------------------------ slide 1
text(c, "Model and fit", 48, 478, 30)
x0, x1 = 56, 76
lines = [
    (x0, "1.  Data", 14),
    (x1, f"a.  Source: clinic's past appointments, {S['n_total']} rows, "
         f"{S['n_noshow']} no-shows ({S['n_noshow']/S['n_total']:.1%})", 11),
    (x1, f"b.  Random 70/30 split, same no-show rate: {S['n_train']} train, "
         f"{S['n_test']} test", 11),
    (x0, "2.  Model", 14),
    (x1, "a.  Decision tree (classification), depth 3", 11),
    (x1, "b.  Outcome: no-show vs checked-in", 11),
    (x1, "c.  Features: prior no-shows, SMS reminder, lead time,", 11),
    (x1, "     new patient, distance, age", 11),
    (x1, "d.  Dropped: appointment hour", 11),
    (x1, "e.  Splits: prior no-shows > SMS reminder > age", 11),
]
y = 440
for x, s, size in lines:
    text(c, s, x, y, size)
    y -= 21 if size == 14 else 17

# tree picture, right side
tw = 470
th = tw * 6 / 13
c.drawImage(str(RES / "tree.png"), W - tw - 30, 248, tw, th)

# fit table, bottom
text(c, "3.  Fit on test appointments", x0, 200, 14)
rows = [["", "TN", "FP", "FN", "TP", "Accuracy", "Precision", "Recall", "Train accuracy"],
        ["Baseline", str(b["TN"]), str(b["FP"]), str(b["FN"]), str(b["TP"]),
         pct(b["accuracy"]), pct(b["precision"]), pct(b["recall"]), "-"],
        ["v1", str(v["TN"]), str(v["FP"]), str(v["FN"]), str(v["TP"]),
         pct(v["accuracy"]), pct(v["precision"]), pct(v["recall"]),
         pct(S["v1_train_accuracy"])]]
table(c, x1, 186, [90, 55, 55, 55, 55, 90, 90, 80, 120], 28, rows, size=12)
text(c, "Precision and recall are on no-shows.", x1, 86, 10, color=GRAY)
c.showPage()

# ------------------------------------------------------------------ slide 2
save = vv["per_year"] - vb["per_year"]
c.setFont(F, 25); c.setFillColor(black)
c.drawString(48, 470, f"Overbooking the slots the tree flags cuts no-show losses from "
                      f"{money(-vb['per_appt'])} to {money(-vv['per_appt'], dec=2)}")
c.drawString(48, 438, f"per appointment, about {money(save)} a year")

text(c, "Rule: overbook if v1 predicts a no-show, otherwise hold", 60, 395, 13)


def describe(path):
    """Turn split conditions into plain words, e.g. '1-2 prior no-shows, no SMS'."""
    lo, hi, parts = {}, {}, []
    for step in path:
        f, op, thr = step.split()
        thr = float(thr)
        if op == "<=":
            hi[f] = min(hi.get(f, 1e9), thr)
        else:
            lo[f] = max(lo.get(f, -1e9), thr)
    if "prior_no_shows" in lo or "prior_no_shows" in hi:
        a = int(lo.get("prior_no_shows", -0.5) + 0.5)
        b_ = hi.get("prior_no_shows")
        if b_ is None:
            parts.append(f"{a}+ prior no-shows")
        else:
            b_ = int(b_ - 0.5)
            parts.append(f"{a} prior no-shows" if a == b_ else f"{a}-{b_} prior no-shows")
    if "sms_reminder" in hi:
        parts.append("no SMS reminder")
    if "sms_reminder" in lo:
        parts.append("SMS reminder sent")
    if "age" in lo:
        parts.append(f"age over {int(lo['age'])}")
    if "age" in hi:
        parts.append(f"age {int(hi['age'])} or under")
    return ", ".join(parts)


def leaf_label(d):
    return f"{describe(d['path'])} ({d['no_show_rate']:.0%} no-show in training)"


rows = [["", "Leaf", "Decision"],
        ["D", leaf_label(D), D["decision"].capitalize()],
        ["E", leaf_label(E), E["decision"].capitalize()]]
table(c, 60, 380, [50, 460, 110], 30, rows, size=13,
      bold_cells={(1, 2), (2, 2)})

rows = [["", "Baseline (hold all)", "v1"],
        [f"Total ({S['n_test']} test appts)", money(vb["total"]), money(vv["total"])],
        ["Per appointment", money(vb["per_appt"], dec=2), money(vv["per_appt"], dec=2)],
        [f"Per year ({S['yearly_appts']:,} appts)", money(vb["per_year"]),
         money(vv["per_year"])]]
table(c, 60, 255, [230, 180, 150], 32, rows, size=14,
      bold_cells={(1, 2), (2, 2), (3, 2)})
text(c, f"Difference: {money(save, sign=True)} per year", 60, 102, 14)
text(c, f"Volume assumed: 40 appointments/day x 250 days = {S['yearly_appts']:,}/year",
     60, 82, 10, color=GRAY)
c.showPage()
c.save()
print("Wrote slides.pdf")
