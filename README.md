# Clinic no-shows: should the clinic overbook this slot?

Predicts which appointments will be no-shows with a classification tree and overbooks those slots.

## Run

```bash
pip install -r requirements.txt
python analysis.py        # split, fit, evaluate, decide, value; writes results/
python build_slides.py    # builds slides.pdf from results/summary.json
```

## Files

| File | What it is |
|---|---|
| `data/clinic_appointments.csv` | 400 past appointments |
| `analysis.py` | Stratified 70/30 split (seed 42), depth-3 tree, test metrics, overbook/hold rule, value |
| `build_slides.py` | Builds `slides.pdf` |
| `results/summary.json` | All headline numbers |
| `results/tree.png`, `results/tree_rules.txt` | The fitted tree |

## Results (seed 42)

- **v1:** decision tree, depth 3, min 5 appointments per leaf. Features: prior_no_shows, sms_reminder, lead_time_days, new_patient, distance_miles, age (appointment_hour dropped). Splits on prior_no_shows, then sms_reminder, then age.
- **Test set (120 appointments):**

| | TN | FP | FN | TP | Accuracy | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Baseline (all show) | 93 | 0 | 27 | 0 | 77.5% | 0% | 0% |
| v1 | 86 | 7 | 7 | 20 | 88.3% | 74.1% | 74.1% |

  v1 training accuracy 83.9% vs test 88.3%: no sign of memorizing.
- **Upcoming:** D → overbook (leaf: 1-2 prior no-shows, no SMS; 56% no-show). E → hold (leaf: 0-2 prior no-shows, SMS sent, age > 18; 4% no-show).
- **Value:** baseline -$27.00 per appointment, v1 -$10.50. At an assumed 10,000 appointments/year (40/day x 250 days): -$270,000 vs -$105,000, a $165,000/year improvement.
