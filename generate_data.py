"""
Builds the input data for Assignment 1 (MLI scheme for domestic production of firearms).

Two kinds of data:

1. REAL, year-level context (downloaded, nothing changed):
   * Defence exports 2016-17 to 2025-26, Rs crore, with the DPSU / private split
     from 2023-24 (PIB releases 1912885, 2117348, 2248124).
   * Defence capital outlay and defence revenue spending of the Centre,
     1987-88 to 2026-27 (RBI Handbook of Statistics, Table 89).
   Both as compiled in github.com/ppatel26/india-by-numbers (MIT licence).

2. SYNTHETIC firm-year panel of licensed small-arms makers (no firm-level
   data on Indian small-arms production is public). Generated with
   np.random.seed(ROLL_NO). The MLI scheme is modelled as starting in FY 2023-24.
   Missing values, outliers, duplicate rows and messy state names are put in
   on purpose so the preprocessing steps have real work to do.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

ROLL_NO = 12413007
np.random.seed(ROLL_NO)
os.makedirs("data/raw", exist_ok=True)

# ---------------------------------------------------------------- 1. real data
COMMIT = "3f98cb13ecfdc73fb0cec679f396d57799e34259"
BASE = (f"https://raw.githubusercontent.com/ppatel26/india-by-numbers/{COMMIT}"
        "/research/data/defence")
for name in ["defence-exports.csv", "defence-spending-1987-2027.csv"]:
    try:
        urllib.request.urlretrieve(f"{BASE}/{name}", f"data/raw/{name}")
        print("downloaded", name)
    except Exception as e:
        print("using saved copy of", name, f"({type(e).__name__})")

ex = pd.read_csv("data/raw/defence-exports.csv")
ex = ex.pivot_table(index="period", columns="exporter", values="value").reset_index()
ex.columns = ["fiscal_year", "exports_dpsu_cr", "exports_total_cr", "exports_private_cr"]
sp = pd.read_csv("data/raw/defence-spending-1987-2027.csv")
sp = sp[sp.measure.isin(["capital outlay: defence", "revenue expenditure: defence"])]
sp = sp.pivot_table(index="period", columns="measure", values="value").reset_index()
sp.columns = ["fiscal_year", "defence_capital_outlay_cr", "defence_revenue_cr"]
macro = sp.merge(ex, on="fiscal_year", how="left")
macro.to_csv("data/defence_macro_real.csv", index=False)
print("Saved data/defence_macro_real.csv", macro.shape)

# ------------------------------------------------------ 2. synthetic firm panel
N_FIRMS = 160
YEARS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
MLI_START = 2                                   # index of 2023-24 in YEARS

states = ["Uttar Pradesh", "Tamil Nadu", "Madhya Pradesh", "Maharashtra", "Telangana",
          "Karnataka", "Punjab", "West Bengal", "Gujarat", "Haryana"]
state_p = [.24, .16, .10, .10, .08, .08, .07, .07, .05, .05]
corridor = {"Uttar Pradesh": "UP Defence Corridor", "Tamil Nadu": "TN Defence Corridor"}
owners = ["DPSU", "Private large", "MSME", "Start-up / JV"]
owner_p = [.08, .20, .55, .17]
products = ["Pistols & revolvers", "Rifles & carbines", "Shotguns",
            "Small-arms ammunition", "Barrels & components"]

firms = pd.DataFrame({
    "firm_id": [f"F{i:03d}" for i in range(1, N_FIRMS + 1)],
    "state": np.random.choice(states, N_FIRMS, p=state_p),
    "ownership": np.random.choice(owners, N_FIRMS, p=owner_p),
    "product_line": np.random.choice(products, N_FIRMS, p=[.22, .18, .14, .26, .20]),
    "licence_year": np.random.randint(2005, 2021, N_FIRMS),
})
firms["cluster"] = firms["state"].map(corridor).fillna("Other states")
scale = firms["ownership"].map({"DPSU": 900, "Private large": 260, "MSME": 25,
                                "Start-up / JV": 40})
firms["capacity_cr"] = (scale * np.random.lognormal(0, .45, N_FIRMS)).round(1)
base_lva = firms["ownership"].map({"DPSU": 68, "Private large": 56, "MSME": 46,
                                   "Start-up / JV": 41})
firms["lva0"] = (base_lva + np.random.normal(0, 7, N_FIRMS)).clip(20, 92)
# who joins the scheme: bigger and more indigenous firms join more often
logit = -1.2 + 0.05 * (firms["lva0"] - 50) + 0.6 * (firms["ownership"] != "MSME")
firms["mli_enrolled"] = np.random.rand(N_FIRMS) < 1 / (1 + np.exp(-logit))

rows = []
for _, f in firms.iterrows():
    util = np.clip(np.random.normal(.55, .12), .2, .9)
    lva = f.lva0
    for t, fy in enumerate(YEARS):
        after = f.mli_enrolled and t >= MLI_START
        growth = np.random.normal(.12 if after else .04, .05)
        util = float(np.clip(util * (1 + growth), .1, .98))
        lva = float(np.clip(lva + (np.random.normal(5, 2) if after else np.random.normal(.8, 1.5)),
                            15, 95))
        output = f.capacity_cr * util
        tier = ("Tier-2 (6%)" if after and lva >= 65 else
                "Tier-1 (4%)" if after and lva >= 50 else "Not eligible")
        rows.append({
            "firm_id": f.firm_id, "fiscal_year": fy, "state": f.state, "cluster": f.cluster,
            "ownership": f.ownership, "product_line": f.product_line,
            "licence_year": f.licence_year, "mli_enrolled": int(f.mli_enrolled),
            "installed_capacity_cr": f.capacity_cr,
            "output_cr": round(output, 2),
            "local_value_addition_pct": round(lva, 1),
            "import_content_pct": round(100 - lva + np.random.normal(0, 2), 1),
            "rnd_spend_pct": round(max(0, np.random.gamma(2, .9) + (0.8 if after else 0)), 2),
            "employees": int(max(8, output * np.random.uniform(5, 9))),
            "govt_orders_cr": round(output * np.random.beta(5, 4), 2),   # police, CAPF, forces
            "exports_cr": round(output * np.random.beta(1.2, 9), 2),
            "delivery_delay_days": int(max(0, np.random.normal(95 - (25 if after else 0), 30))),
            "incentive_tier": tier,
        })
panel = pd.DataFrame(rows)

# incentive = tier rate x growth in output over the FY 2022-23 base year
base = panel[panel.fiscal_year == "2022-23"].set_index("firm_id")["output_cr"]
rate = panel["incentive_tier"].map({"Tier-1 (4%)": .04, "Tier-2 (6%)": .06}).fillna(0)
panel["incentive_paid_cr"] = (rate * (panel["output_cr"] - panel["firm_id"].map(base))
                              .clip(lower=0)).round(2)

# -------------------------------------------- inject data-quality problems
for col in ["local_value_addition_pct", "rnd_spend_pct", "delivery_delay_days"]:
    panel.loc[panel.sample(frac=.06, random_state=ROLL_NO).index, col] = np.nan
bad = panel.sample(6, random_state=ROLL_NO + 1).index
panel.loc[bad, "output_cr"] = panel.loc[bad, "output_cr"] * 10      # typing errors
alias = {"Uttar Pradesh": "U.P.", "Tamil Nadu": "TN", "Madhya Pradesh": "M.P.",
         "West Bengal": "W. Bengal"}
messy = panel.sample(frac=.04, random_state=ROLL_NO + 2).index
panel.loc[messy, "state"] = panel.loc[messy, "state"].map(lambda s: alias.get(s, s.upper()))
panel = pd.concat([panel, panel.sample(5, random_state=ROLL_NO + 3)], ignore_index=True)
panel.to_csv("data/firm_panel.csv", index=False)
print("Saved data/firm_panel.csv", panel.shape)

# ----------------------------------- semi-structured inspection records (JSON)
findings = ["register not updated", "storage lapse", "serial marking gap",
            "export licence delay", "test-firing record missing", "no deviation"]
records = []
for fid in firms.firm_id:
    for _ in range(np.random.randint(0, 4)):
        found = list(np.random.choice(findings, np.random.randint(1, 3), replace=False))
        records.append({
            "firm_id": fid,
            "inspection": {
                "fiscal_year": str(np.random.choice(YEARS)),
                "authority": str(np.random.choice(["MHA licensing", "State police",
                                                   "DGQA quality audit"])),
                "findings": [str(x) for x in found],
                "severity": "none" if found == ["no deviation"] else
                            str(np.random.choice(["minor", "major"], p=[.8, .2])),
            },
        })
with open("data/inspections.json", "w") as fh:
    json.dump(records, fh, indent=2)
print("Saved data/inspections.json", len(records), "records")
