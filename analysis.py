"""
Assignment 1 - Manufacturing Linked Incentive (MLI) scheme for domestic production
of firearms. Full analytics pipeline on the firm-year panel (synthetic, seeded) and the
real defence production / export context (PIB, RBI).

Run from the repository root:  python src/analysis.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_absolute_error
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROLL_NO = 12413007
np.random.seed(ROLL_NO)
os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
YEARS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
OWNERS = ["DPSU", "Private large", "MSME", "Start-up / JV"]


def heading(text):
    print("\n" + "-" * 72 + "\n" + text + "\n" + "-" * 72)


df = pd.read_csv("data/firm_panel.csv")
macro = pd.read_csv("data/defence_macro_real.csv")
with open("data/inspections.json") as fh:
    insp = pd.json_normalize(json.load(fh))

# ======================================================================
heading("1. DATA EXPLORATION")
print("Firm panel shape:", df.shape, "| firms:", df.firm_id.nunique(), "| years:", YEARS)
print(df.dtypes.value_counts().to_dict())
num_cols = ["installed_capacity_cr", "output_cr", "local_value_addition_pct",
            "import_content_pct", "rnd_spend_pct", "employees", "govt_orders_cr",
            "exports_cr", "delivery_delay_days", "incentive_paid_cr"]
print(df[num_cols].describe().T.round(1))
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("Exact duplicate rows:", int(df.duplicated().sum()))
print("Skewness:\n", df[num_cols].skew().round(2))
print("\nState labels as typed:", df.state.nunique(), "distinct")
print("Inspection JSON flattened:", list(insp.columns))

# ======================================================================
heading("2. VERACITY AUDIT")
print("Rows with output > installed capacity (impossible):",
      int((df.output_cr > df.installed_capacity_cr).sum()))
gap = (df.local_value_addition_pct + df.import_content_pct - 100).abs()
print("Rows where local value addition + import content is off 100% by > 6 points:",
      int((gap > 6).sum()))
print("Incentive paid to firms not in the scheme:",
      int(((df.mli_enrolled == 0) & (df.incentive_paid_cr > 0)).sum()))
print("Fiscal-year labels:", sorted(df.fiscal_year.unique()))
print("Licence year after the panel year:",
      int((df.licence_year > df.fiscal_year.str[:4].astype(int)).sum()))

# ======================================================================
heading("3. CLEANING + INTEGRATION (state names, inspections JSON, real macro data)")
df = df.drop_duplicates().reset_index(drop=True)
alias = {"U.P.": "Uttar Pradesh", "TN": "Tamil Nadu", "M.P.": "Madhya Pradesh",
         "W. Bengal": "West Bengal"}
before = df.state.nunique()
df["state"] = df.state.replace(alias).str.title()
print(f"Duplicates removed -> {len(df)} rows; state labels {before} -> {df.state.nunique()}")
insp["major"] = (insp["inspection.severity"] == "major").astype(int)
agg = insp.groupby("firm_id").agg(inspections=("major", "size"), major_findings=("major", "sum"))
df = df.merge(agg, on="firm_id", how="left").fillna({"inspections": 0, "major_findings": 0})
df = df.merge(macro[["fiscal_year", "defence_capital_outlay_cr", "exports_total_cr"]],
              on="fiscal_year", how="left")
print(df[["firm_id", "fiscal_year", "state", "inspections", "major_findings",
          "defence_capital_outlay_cr"]].head(6).to_string(index=False))

# ======================================================================
heading("4. OUTLIERS: output typed ten times too large")
df["utilisation"] = df.output_cr / df.installed_capacity_cr
u = df.utilisation
z = (u - u.mean()) / u.std()
q1, q3 = u.quantile([.25, .75])
lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print(f"Z-score |z| > 3: {int((z.abs() > 3).sum())} rows; "
      f"Tukey fences [{lo:.2f}, {hi:.2f}]: {int(((u < lo) | (u > hi)).sum())} rows")
bad = df.utilisation > 1
print(df.loc[bad, ["firm_id", "fiscal_year", "installed_capacity_cr", "output_cr"]]
      .to_string(index=False))
# fix: blank the value and fill it from the same firm's neighbouring years
df.loc[bad, "output_cr"] = np.nan
df = df.sort_values(["firm_id", "fiscal_year"])
df["output_cr"] = df.groupby("firm_id").output_cr.transform(
    lambda s: s.interpolate(limit_direction="both"))
df["utilisation"] = df.output_cr / df.installed_capacity_cr
print("After the fix, max utilisation =", round(df.utilisation.max(), 3))

# ======================================================================
heading("5. MISSING VALUES: comparing imputers on hidden local-value-addition values")
cols = ["local_value_addition_pct", "utilisation", "rnd_spend_pct", "delivery_delay_days",
        "mli_enrolled"]
known = df.dropna(subset=cols)[cols].reset_index(drop=True)
rng = np.random.default_rng(ROLL_NO)
hide = rng.choice(len(known), int(.1 * len(known)), replace=False)
masked = known.copy()
masked.loc[hide, "local_value_addition_pct"] = np.nan
truth = known.loc[hide, "local_value_addition_pct"]
for name, imp in {"Mean": SimpleImputer(strategy="mean"),
                  "Median": SimpleImputer(strategy="median"),
                  "k-NN (k=5)": Pipeline([("s", StandardScaler()), ("i", KNNImputer())]),
                  "Regression": IterativeImputer(LinearRegression(), random_state=ROLL_NO)}.items():
    out = imp.fit_transform(masked)
    if name.startswith("k-NN"):
        out = imp.named_steps["s"].inverse_transform(out)
    print(f"{name:<11} MAE = {mean_absolute_error(truth, out[hide, 0]):.2f} points "
          f"({len(hide)} hidden values)")

# ======================================================================
heading("6. NOISE SMOOTHING BY BINNING (delivery delay, 5 equal-width bins)")
dd = df[["firm_id", "fiscal_year", "delivery_delay_days"]].dropna().copy()
dd["bin"] = pd.cut(dd.delivery_delay_days, 5)
dd["smoothed"] = dd.groupby("bin", observed=True).delivery_delay_days.transform("mean").round(1)
print(dd.head(8).to_string(index=False))

# ======================================================================
heading("7. REDUNDANCY: PEARSON r AND CHI-SQUARE")
corr_cols = ["installed_capacity_cr", "output_cr", "employees", "govt_orders_cr",
             "local_value_addition_pct", "import_content_pct", "rnd_spend_pct",
             "delivery_delay_days"]
corr = df[corr_cols].corr()
print(corr.round(2))
pairs = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(corr_cols)
         for b in corr_cols[i + 1:] if abs(corr.loc[a, b]) > 0.9]
print("Pairs with |r| > 0.9:", pairs)
firm = df.drop_duplicates("firm_id")
ct = pd.crosstab(firm.ownership, firm.mli_enrolled).reindex(OWNERS)
chi2, p_chi, dof, expct = stats.chi2_contingency(ct)
print(ct)
print(f"Chi-square (ownership x enrolled) = {chi2:.2f}, dof = {dof}, p = {p_chi:.3g}, "
      f"smallest expected = {expct.min():.1f}")

# ======================================================================
heading("8. LEAKAGE-FREE PIPELINE: will a firm qualify for the incentive this year?")
df["eligible"] = (df.incentive_tier != "Not eligible").astype(int)
g = df.groupby("firm_id")
for c in ["local_value_addition_pct", "utilisation", "rnd_spend_pct", "delivery_delay_days"]:
    df["lag_" + c] = g[c].shift(1)
# this year's local value addition and output decide the tier, so only last year's
# figures and fixed firm facts are used as inputs. Enrolment is left out too: the
# question is whether last year's numbers alone show who will qualify.
num_f = ["lag_local_value_addition_pct", "lag_utilisation", "lag_rnd_spend_pct",
         "lag_delivery_delay_days", "major_findings", "installed_capacity_cr"]
cat_f = ["ownership", "product_line", "cluster"]
m = df[df.fiscal_year >= "2023-24"]
train, test = m[m.fiscal_year < "2025-26"], m[m.fiscal_year == "2025-26"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", KNNImputer()), ("sc", StandardScaler())]), num_f),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_f)])
clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))])
clf.fit(train[num_f + cat_f], train.eligible)
pred = clf.predict(test[num_f + cat_f])
base = DummyClassifier(strategy="most_frequent").fit(train[num_f], train.eligible)
print(f"Train FY 2023-24 and 2024-25: {len(train)} rows; test FY 2025-26: {len(test)} rows")
print(f"Logistic pipeline: accuracy = {accuracy_score(test.eligible, pred):.3f}, "
      f"F1 = {f1_score(test.eligible, pred):.3f}")
print(f"Majority-class baseline: accuracy = "
      f"{accuracy_score(test.eligible, base.predict(test[num_f])):.3f}")
print(classification_report(test.eligible, pred, target_names=["not eligible", "eligible"]))

# ======================================================================
heading("9. PCA ON FY 2025-26 FIRM PROFILES")
last = df[df.fiscal_year == "2025-26"].set_index("firm_id")
prof_cols = ["utilisation", "local_value_addition_pct", "rnd_spend_pct",
             "delivery_delay_days", "govt_orders_cr", "exports_cr", "major_findings"]
prof = last[prof_cols].copy()
prof[["govt_orders_cr", "exports_cr"]] = np.log1p(prof[["govt_orders_cr", "exports_cr"]])
Z = Pipeline([("i", KNNImputer()), ("s", StandardScaler())]).fit_transform(prof)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
print("Cumulative explained variance:", cum.round(3))
print("Components for 90%:", int(np.argmax(cum >= .9) + 1))
print("PC1 loadings:", {c: round(float(v), 2) for c, v in zip(prof_cols, pca.components_[0])})

heading("10. k-MEANS FIRM SEGMENTS")
for k in range(2, 6):
    print(f"k={k}: silhouette = "
          f"{silhouette_score(Z, KMeans(k, n_init=10, random_state=ROLL_NO).fit_predict(Z)):.3f}")
km = KMeans(3, n_init=10, random_state=ROLL_NO).fit(Z)
last["segment"] = km.labels_
seg = last.groupby("segment").agg(firms=("ownership", "size"),
                                  enrolled_share=("mli_enrolled", "mean"),
                                  utilisation=("utilisation", "mean"),
                                  lva=("local_value_addition_pct", "mean"),
                                  rnd=("rnd_spend_pct", "mean"),
                                  delay=("delivery_delay_days", "mean"),
                                  output_cr=("output_cr", "median"))
print(seg.round(2))

heading("11. PARAMETRIC REGRESSION AND STRATIFIED SAMPLING")
fit = stats.linregress(np.log(last.installed_capacity_cr), np.log(last.output_cr))
print(f"log(output) = {fit.intercept:.3f} + {fit.slope:.3f} x log(capacity)  (r = {fit.rvalue:.3f}); "
      f"{len(last)} firms summarised by 2 numbers")
strat = firm.groupby("ownership", group_keys=False).sample(frac=.25, random_state=ROLL_NO)
print("Stratified 25% sample of firms by ownership:", strat.ownership.value_counts().to_dict())

heading("12. NORMALISATION AND DISCRETISATION")
o = last.output_cr
print("Min-max output range:", float(MinMaxScaler().fit_transform(o.to_frame()).min()),
      float(MinMaxScaler().fit_transform(o.to_frame()).max()))
zs = StandardScaler().fit_transform(o.to_frame())
print(f"Z-score output: mean = {abs(zs.mean()):.2f}, sd = {zs.std():.2f}, max = {zs.max():.2f}")
j = int(np.ceil(np.log10(o.max())))
print(f"Decimal scaling (/10^{j}): max = {o.max() / 10 ** j:.4f}")
print("Equal-frequency LVA levels:",
      pd.qcut(last.local_value_addition_pct, 3, labels=["Low", "Medium", "High"])
      .value_counts().to_dict())
sup = df[(df.mli_enrolled == 1) & (df.fiscal_year >= "2023-24")].dropna(
    subset=["local_value_addition_pct"])
tree = DecisionTreeClassifier(max_leaf_nodes=3, random_state=ROLL_NO)
tree.fit(sup[["local_value_addition_pct"]], sup.incentive_tier)
cuts = sorted(round(float(t), 1) for t in tree.tree_.threshold if t != -2)
print("Supervised cut points on LVA learned from the incentive tier:", cuts)

# ======================================================================
heading("13. OLAP CUBE (cluster > state > firm, fiscal year, product line)")
roll = df.pivot_table(index="cluster", columns="fiscal_year", values="output_cr", aggfunc="sum")
print("ROLL-UP firm -> cluster, output Rs crore:\n", roll.round(0))
print("\nDRILL-DOWN UP Defence Corridor, FY 2025-26, by product line:\n",
      df[(df.cluster == "UP Defence Corridor") & (df.fiscal_year == "2025-26")]
      .groupby("product_line")[["output_cr", "incentive_paid_cr"]].sum().round(1))
sl = df[df.fiscal_year == "2025-26"]
print(f"\nSLICE FY 2025-26: output = Rs {sl.output_cr.sum():,.0f} crore, "
      f"incentive = Rs {sl.incentive_paid_cr.sum():,.1f} crore")
dc = df[df.ownership.isin(["MSME", "Start-up / JV"]) & (df.mli_enrolled == 1)]
print(f"DICE MSME + start-ups in the scheme: {dc.firm_id.nunique()} firms, "
      f"incentive = Rs {dc.incentive_paid_cr.sum():,.1f} crore")
pv = df.pivot_table(index="ownership", columns="fiscal_year", values="output_cr", aggfunc="sum")
print("\nPIVOT ownership x year, output Rs crore:\n", pv.reindex(OWNERS).round(0))

# ======================================================================
heading("14. HYPOTHESIS TESTS: did output grow faster in the scheme?")
w = df.pivot_table(index="firm_id", columns="fiscal_year", values="output_cr")
grow = pd.DataFrame({
    "pre": 100 * (w["2022-23"] / w["2021-22"] - 1),                      # before the scheme
    "post": 100 * ((w["2025-26"] / w["2022-23"]) ** (1 / 3) - 1),         # yearly, after
}).join(last[["incentive_tier", "mli_enrolled"]])
t_pre = stats.ttest_ind(grow.pre[grow.mli_enrolled == 1], grow.pre[grow.mli_enrolled == 0],
                        equal_var=False)
print(f"Before the scheme: growth {grow.pre[grow.mli_enrolled == 1].mean():.1f}% (joined later) vs "
      f"{grow.pre[grow.mli_enrolled == 0].mean():.1f}% (never joined), Welch p = {t_pre.pvalue:.3g}")
order = ["Not eligible", "Tier-1 (4%)", "Tier-2 (6%)"]
gs = [grow.loc[grow.incentive_tier == t, "post"] for t in order]
F, p_anova = stats.f_oneway(*gs)
print("Yearly output growth after the scheme, by FY 2025-26 tier:",
      {t: round(float(x.mean()), 1) for t, x in zip(order, gs)},
      "| firms:", {t: len(x) for t, x in zip(order, gs)})
print(f"One-way ANOVA: F = {F:.2f}, p = {p_anova:.3g} ->",
      "reject H0" if p_anova < .05 else "fail to reject H0", "at alpha = 0.05")
extra = (w["2025-26"] - w["2022-23"])[last.mli_enrolled == 1].sum()
paid = df.loc[df.mli_enrolled == 1, "incentive_paid_cr"].sum()
print(f"Scheme cost: Rs {paid:,.1f} crore paid for Rs {extra:,.0f} crore of extra yearly output "
      f"by FY 2025-26 (Rs {paid / extra:.3f} per rupee)")

heading("15. REAL CONTEXT: defence exports and capital outlay (PIB, RBI)")
mm = macro[macro.fiscal_year >= "2016-17"].copy()
print(mm.to_string(index=False))
priv = mm.dropna(subset=["exports_private_cr"])
print("Private share of defence exports:",
      {r.fiscal_year: round(100 * r.exports_private_cr / r.exports_total_cr, 1)
       for r in priv.itertuples()})

# ======================================================================
heading("16. CHARTS")
gr = grow.dropna(subset=["post"])


def save(name, draw):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    draw(ax)
    fig.tight_layout()
    fig.savefig(f"outputs/{name}.png")
    plt.close(fig)


def ecdf(ax, x, label):
    x = np.sort(x.dropna())
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label)


save("01_histogram", lambda ax: (sns.histplot(last.local_value_addition_pct, bins=20, ax=ax),
                                 ax.axvline(50, ls="--", c="k"), ax.axvline(65, ls=":", c="k"),
                                 ax.set(title="Local value addition, FY 2025-26 (tier lines 50, 65)",
                                        xlabel="local value addition (%)")))
save("02_ecdf", lambda ax: ([ecdf(ax, gr.loc[gr.mli_enrolled == k, "post"], lab)
                             for k, lab in [(0, "not in scheme"), (1, "in scheme")]],
                            ax.legend(), ax.set(title="ECDF of yearly output growth after FY 2022-23",
                                                xlabel="growth (%)")))
save("03_boxplot", lambda ax: (sns.boxplot(data=gr, x="incentive_tier", y="post", order=order, ax=ax),
                               ax.set(title=f"Output growth by tier (ANOVA p = {p_anova:.2g})",
                                      xlabel="", ylabel="yearly growth (%)")))
save("04_violin", lambda ax: (sns.violinplot(data=df, x="ownership", y="delivery_delay_days",
                                             order=OWNERS, ax=ax, cut=0),
                              ax.set(title="Delivery delay by ownership", xlabel="")))

fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), dpi=200)
sns.histplot(last.local_value_addition_pct, bins=20, ax=ax[0, 0])
ax[0, 0].axvline(50, ls="--", c="k")
ax[0, 0].axvline(65, ls=":", c="k")
ax[0, 0].set(title="Local value addition, FY 2025-26", xlabel="%")
for k, lab in [(0, "not in scheme"), (1, "in scheme")]:
    ecdf(ax[0, 1], gr.loc[gr.mli_enrolled == k, "post"], lab)
ax[0, 1].legend()
ax[0, 1].set(title="ECDF: yearly output growth after FY 2022-23", xlabel="growth (%)")
sns.boxplot(data=gr, x="incentive_tier", y="post", order=order, ax=ax[0, 2])
ax[0, 2].set(title=f"Growth by tier: F = {F:.1f}, p = {p_anova:.2g}", xlabel="", ylabel="%")
sns.violinplot(data=df, x="ownership", y="delivery_delay_days", order=OWNERS, ax=ax[1, 0], cut=0)
ax[1, 0].set(title="Delivery delay (days) by ownership", xlabel="")
ax[1, 1].bar(mm.fiscal_year, mm.exports_total_cr / 1000, color="tab:green")
ax[1, 1].set_ylabel("exports (Rs '000 crore)", color="tab:green")
ax[1, 1].tick_params(axis="x", rotation=45)
tw = ax[1, 1].twinx()
tw.plot(mm.fiscal_year, mm.defence_capital_outlay_cr / 1e5, "o-", c="tab:red")
tw.set_ylabel("capital outlay (Rs lakh crore)", color="tab:red")
tw.grid(False)
ax[1, 1].set(title="REAL: defence exports (bars) and capital outlay (line)", xlabel="")
sns.heatmap(pv.reindex(OWNERS) / 1000, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax[1, 2])
ax[1, 2].set(title="Output by ownership and year (Rs '000 crore)", xlabel="", ylabel="")
fig.suptitle("MLI Scheme for Domestic Production of Firearms - Executive Dashboard "
             "(synthetic firm panel + real PIB/RBI context)", fontsize=14)
fig.tight_layout()
fig.savefig("outputs/dashboard_assignment1.png")
plt.close(fig)
print("Saved charts to outputs/")
