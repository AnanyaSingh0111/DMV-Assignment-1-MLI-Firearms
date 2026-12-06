# DMV Assignment 1 – MLI Scheme for Domestic Production of Firearms

**Course:** Data Mining and Visualization (Experiments for Data Analytics and Visualization), IIIT Sonepat
**Student:** Madhav Arora, Roll No. 12413007, B.Tech Data Science and Analytics (2024–2028)
**Submitted to:** Dr. Mukesh Mann

## What this repository does

It studies how a Manufacturing Linked Incentive (MLI) scheme could change domestic production of
small arms and ammunition in India: output, local value addition, delivery delays, and what the
incentive costs per rupee of extra output. The full analytics lifecycle from the course is applied:
exploration, veracity audit, preprocessing, a leakage-free scikit-learn pipeline, data reduction,
OLAP operations, hypothesis testing and an executive dashboard.

## Data

| File | Real or synthetic | What it holds |
|---|---|---|
| `data/defence_macro_real.csv` | **Real** | Defence exports 2016-17 to 2025-26 (PIB releases 1912885, 2117348, 2248124) and the Centre's defence capital outlay and revenue spending 1987-88 to 2026-27 (RBI Handbook, Table 89), via [india-by-numbers](https://github.com/ppatel26/india-by-numbers) (MIT licence) |
| `data/firm_panel.csv` | Synthetic | 160 licensed small-arms makers x 5 fiscal years, seeded with `np.random.seed(12413007)` |
| `data/inspections.json` | Synthetic | Semi-structured licence and quality inspection records |

No firm-level production data on Indian small arms is public, so the firm panel is generated.
The relationships in it were built in, so its numbers show the method and do not describe real firms.

## How to run

```bash
pip install -r requirements.txt
python src/generate_data.py      # downloads the real data and builds the synthetic panel
python src/analysis.py           # runs everything and writes charts to outputs/
```

## Layout

```
data/           input files (real + synthetic)
src/            generate_data.py, analysis.py
outputs/        charts, dashboard_assignment1.png, console_output.txt
```
