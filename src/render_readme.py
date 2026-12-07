"""Regenerate every generated block of README.md from results/:   python src/render_readme.py

Blocks: OPENSET (from render_openset_readme.py), HELDOUT, UNSW. The main results table rows and the SMOTE sentence are
produced by main_table_rows() / smote_sentence() and checked by verify_readme.py. Assertions guard the wording: if a
re-run changes a qualitative pattern, rendering stops and the text must be revised.
"""
import json, os
import pandas as pd
import render_openset_readme as ro
from render_openset_readme import ROOT, pct, f3, COMB, ORDER, NAME

R = os.path.join(ROOT, "results")
THREE = ["isolation forest", "mahalanobis", "max-softmax"]


def main_table_rows():
    m = pd.read_csv(f"{R}/metrics_all_runs.csv")
    mean, sd = m.groupby(["model", "strategy"]).mean(numeric_only=True), m.groupby(["model", "strategy"]).std(numeric_only=True)
    out = {}
    for model in ["SVM", "ANN"]:
        for strat in ["none", "class_weight", "oversample", "smote"]:
            r = mean.loc[(model, strat)]
            f1 = f3(r.macro_f1) if model == "SVM" else f"{f3(r.macro_f1)} ± {f3(sd.loc[(model, strat), 'macro_f1'])}"
            cells = [model, strat, f3(r.train_acc), f3(r.test_acc), f1, f3(r.R_R2L), f3(r.R_U2R), f3(r.P_U2R)]
            out[(model, strat)] = "| " + " | ".join(cells) + " |"
    return out, mean, sd


def smote_sentence():
    _, mean, sd = main_table_rows()
    g = lambda mo, s, c: mean.loc[(mo, s), c]
    for mo in ["SVM", "ANN"]:
        assert abs(g(mo, "smote", "macro_f1") - g(mo, "oversample", "macro_f1")) < 0.02, "SMOTE wording needs revising"
    return ("SMOTE is not distinguishable from random oversampling within seed noise: macro-F1 "
            f"{f3(g('SVM', 'smote', 'macro_f1'))} vs {f3(g('SVM', 'oversample', 'macro_f1'))} (SVM) and "
            f"{f3(g('ANN', 'smote', 'macro_f1'))} ± {f3(sd.loc[('ANN', 'smote'), 'macro_f1'])} vs "
            f"{f3(g('ANN', 'oversample', 'macro_f1'))} ± {f3(sd.loc[('ANN', 'oversample'), 'macro_f1'])} (ANN); "
            f"U2R recall {f3(g('SVM', 'smote', 'R_U2R'))} vs {f3(g('SVM', 'oversample', 'R_U2R'))} (SVM) and "
            f"{f3(g('ANN', 'smote', 'R_U2R'))} vs {f3(g('ANN', 'oversample', 'R_U2R'))} (ANN).")


def _footer(info, where):
    git = info.get("git")
    gtxt = ("`" + git["commit"][:10] + "`" + (" with uncommitted changes" if git["uncommitted_changes"] else "")) if git else "not recorded"
    return (f"*Generated from `{where}` (Python {info['python']}, scikit-learn {info['scikit-learn']}, pandas {info['pandas']}; "
            f"run recorded {info['utc']}; git commit {gtxt}).*")


def render_heldout():
    H = f"{R}/heldout"
    runs = pd.read_csv(f"{H}/heldout_runs.csv")
    pred = pd.read_csv(f"{H}/heldout_predictions.csv").groupby("held_out").mean(numeric_only=True)
    info = json.load(open(f"{H}/run_info.json"))
    op = pd.read_csv(f"{R}/openset/openset_runs.csv").groupby("method").mean(numeric_only=True)
    seeds = runs.seed.nunique()
    meta = runs.drop_duplicates("held_out").set_index("held_out")
    per = runs.groupby(["held_out", "method"]).mean(numeric_only=True)
    ov = runs.groupby(["seed", "method"]).mean(numeric_only=True)
    g, s = ov.groupby("method").mean(), ov.groupby("method").std()
    mah, ms, iso = (per.xs(k, level="method") for k in ["mahalanobis", "max-softmax", "isolation forest"])
    types = list(meta.index)
    need = {"ipsweep", "back", "guess_passwd"}
    assert need <= set(types), f"held-out run must include {need} for the wording below"

    assert all(0.04 < g.loc[m, "flag_rate_seen"] < 0.06 for m in THREE), "false-alarm wording needs revising"
    assert op.loc["mahalanobis", "flag_rate_seen_attack"] > g.loc["mahalanobis", "flag_rate_seen_attack"], "shift wording needs revising"
    assert mah.flag_rate_unseen.max() > 0.9 and mah.flag_rate_unseen.min() < 0.05, "heterogeneity wording needs revising"
    assert mah.loc["ipsweep", "auroc_all"] > 0.9 and mah.loc["ipsweep", "flag_rate_unseen"] < 0.05, "AUROC-vs-threshold wording needs revising"
    assert (pred.loc[["back", "guess_passwd"], "pred_normal"] >= 0.99).all() and (ms.loc[["back", "guess_passwd"], "flag_rate_unseen"] <= 0.02).all(), "confident-normal wording needs revising"
    auc = pd.DataFrame({"iso": iso.auroc_all, "mah": mah.auroc_all, "ms": ms.auroc_all})
    assert auc.idxmax(axis=1).nunique() >= 2, "'no alarm best on every type' wording needs revising"
    iso_bad = [t for t in types if iso.loc[t, "auroc_vs_seen_attacks"] < 0.5]
    assert iso_bad, "Isolation Forest wording needs revising"

    tlist = ", ".join(f"`{t}`" for t in types)
    hi, lo = mah.auroc_all.idxmax(), mah.auroc_all.idxmin()
    fh, fl = mah.flag_rate_unseen.idxmax(), mah.flag_rate_unseen.idxmin()
    L = [f"""### Held-out attack types inside KDDTrain+ (no test-file shift)

The `KDDTest+` analysis above mixes "new attack type" with test-file shift. To separate them, each of {len(types)} attack types ({tlist}) is removed
from training entirely, the detector is fit on the remaining data, and the held-out rows are compared with fresh rows of the types the model did
train on. Held-out and fresh rows come from the same file, so there is no distribution shift between them. Setup as above (thresholds at the 95th
percentile of a validation slice, early-stopped MLP); {seeds} seeds (`python src/run_heldout.py --seeds 0 1`). The types were chosen by size (at least 30 rows)
across categories, not at random, and each is a new *type* inside a category whose other types stay in training (for example `satan` is held out while
`ipsweep` and `portsweep` remain), so this is a milder test than a wholly new category.

| Alarm | AUROC: held-out vs fresh seen rows | AUROC: held-out vs fresh seen-type attacks only | Held-out rows flagged | Fresh seen rows flagged |
|---|---|---|---|---|"""]
    for m in ORDER:
        x, sx = g.loc[m], s.loc[m]
        a1 = f"{f3(x.auroc_all)} ± {f3(sx.auroc_all)}" if m in THREE else "–"
        a2 = f"{f3(x.auroc_vs_seen_attacks)} ± {f3(sx.auroc_vs_seen_attacks)}" if m in THREE else "–"
        L.append(f"| {NAME[m]} | {a1} | {a2} | {pct(x.flag_rate_unseen)} | {pct(x.flag_rate_seen)} |")
    L.append("\nEach row is the mean over held-out types (equal weight per type) and then over seeds; ± is the spread across seeds.\n")
    L.append("| Held-out type (category) | n | Mahalanobis: AUROC / flagged | Max-softmax: AUROC / flagged | Isolation Forest: AUROC / flagged | ANN labels it normal |\n|---|---|---|---|---|---|")
    for t in mah.sort_values("auroc_all", ascending=False).index:
        cell = lambda d: f"{f3(d.loc[t, 'auroc_all'])} / {pct(d.loc[t, 'flag_rate_unseen'])}"
        L.append(f"| `{t}` ({meta.loc[t, 'category']}) | {int(meta.loc[t, 'n_unseen'])} | {cell(mah)} | {cell(ms)} | {cell(iso)} | {pct(pred.loc[t, 'pred_normal'])} |")
    gm, gc = g.loc["mahalanobis"], g.loc[COMB]
    L.append(f"""
- **No shift, so the false-alarm rate is as designed.** Fresh seen rows are flagged {pct(g.loc['mahalanobis', 'flag_rate_seen'])} (Mahalanobis), {pct(g.loc['max-softmax', 'flag_rate_seen'])} (max-softmax) and {pct(g.loc['isolation forest', 'flag_rate_seen'])} (Isolation Forest), against a 5% target. On `KDDTest+` the Mahalanobis alarm flagged {pct(op.loc['mahalanobis', 'flag_rate_seen_attack'])} of seen-type attack rows, but only {pct(gm.flag_rate_seen_attack)} here. That gap is the test-file shift described in Caveat 2.
- **The novelty signal is real but depends heavily on the type.** Mahalanobis AUROC runs from {f3(mah.auroc_all.min())} (`{lo}`) to {f3(mah.auroc_all.max())} (`{hi}`), and the share of held-out rows it flags from {pct(mah.flag_rate_unseen.min())} (`{fl}`) to {pct(mah.flag_rate_unseen.max())} (`{fh}`). No alarm is best on every type.
- **AUROC and the operating point can disagree.** `ipsweep` has Mahalanobis AUROC {f3(mah.loc['ipsweep', 'auroc_all'])} but only {pct(mah.loc['ipsweep', 'flag_rate_unseen'])} of its rows exceed the validation threshold: its scores are higher than most seen rows, but mostly below the 95th-percentile cut-off.
- **Confidently labelled "normal".** The ANN labels `back` and `guess_passwd` "normal" for {pct(pred.loc['back', 'pred_normal'])} and {pct(pred.loc['guess_passwd', 'pred_normal'])} of their rows with mean confidence {f3(pred.loc['back', 'mean_conf_unseen'])} and {f3(pred.loc['guess_passwd', 'mean_conf_unseen'])}, and max-softmax flags only {pct(ms.loc['back', 'flag_rate_unseen'])} and {pct(ms.loc['guess_passwd', 'flag_rate_unseen'])} of them: the same failure mode as the SNMP types on `KDDTest+`.
- **Isolation Forest is the weakest.** Against fresh seen-type attacks only, its AUROC averages {f3(g.loc['isolation forest', 'auroc_vs_seen_attacks'])} and is below 0.5 for {", ".join(f"`{t}`" for t in iso_bad)}, where it flags known attacks more often than the held-out type.
- **Combined alarm.** Mahalanobis OR max-softmax flags {pct(gc.flag_rate_unseen)} of held-out rows at {pct(gc.flag_rate_seen)} false alarms on fresh seen rows.
- **Limits.** Only {len(types)} types and {seeds} seeds; the smallest types (`buffer_overflow`, `guess_passwd`) give noisy rates; per-type results vary too much to quote a single detection rate.

{_footer(info, 'results/heldout/')}
""")
    return "\n".join(L)


STATIC_UNSW = """### Second dataset: UNSW-NB15 (code ready, not yet run)

No UNSW-NB15 results are reported in this repository yet. `src/unsw.py` and `src/run_unsw.py` implement the same experiments on the official
UNSW-NB15 training/testing CSVs (10 classes; imbalance strategies none / class_weight / oversample / smote; leave-one-category-out novelty on the training
file, because the official split has no unseen attack categories). They have only been exercised on synthetic data with the same columns.
The data are not stored here: download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` (CSV Files > Training and Testing Sets) from
https://research.unsw.edu.au/projects/unsw-nb15-dataset, put them in `data/unsw/`, run `python src/run_unsw.py --data data/unsw --mode both --seeds 0 1`,
then `python src/render_readme.py` to fill this section from `results/unsw/`. Dataset reference: Moustafa and Slay (2015), "UNSW-NB15", MilCIS."""


def render_unsw():
    U = f"{R}/unsw"
    if not (os.path.exists(f"{U}/run_info.json") and os.path.exists(f"{U}/unsw_grid_runs.csv")):
        return STATIC_UNSW
    info = json.load(open(f"{U}/run_info.json"))
    runs = pd.read_csv(f"{U}/unsw_grid_runs.csv")
    g, sd = runs.groupby("strategy").mean(numeric_only=True), runs.groupby("strategy").std(numeric_only=True)
    order = [x for x in ["none", "class_weight", "oversample", "smote"] if x in g.index]
    others = [x for x in order if x != "none"]
    rare = [c for c in ["Analysis", "Backdoor", "Shellcode", "Worms"] if f"R_{c}" in runs.columns]
    assert "none" in g.index and len(others) == 3 and {"Worms", "Backdoor"} <= set(rare), "UNSW grid must include all four strategies"
    assert (g.loc[others, "macro_f1"] <= g.loc["none", "macro_f1"] + 0.01).all(), "UNSW macro-F1 wording needs revising"
    assert (g.loc[others, "test_acc"] < g.loc["none", "test_acc"]).all() and (g.loc[others, "R_Normal"] < g.loc["none", "R_Normal"]).all(), "UNSW accuracy wording needs revising"
    for c in ["Worms", "Backdoor"]:
        assert (g.loc[others, f"R_{c}"] > g.loc["none", f"R_{c}"]).all() and (g.loc[others, f"P_{c}"] < g.loc["none", f"P_{c}"]).all(), f"UNSW {c} wording needs revising"
    _, kdd, _ = main_table_rows()
    assert all(kdd.loc[(mo, "none"), "macro_f1"] < kdd.loc[(mo, st), "macro_f1"] for mo in ["SVM", "ANN"] for st in ["class_weight", "oversample", "smote"]), "'differs from NSL-KDD' wording needs revising"
    rg = lambda col, c: f"{f3(g.loc[others, f'{col}_{c}'].min())}–{f3(g.loc[others, f'{col}_{c}'].max())}"
    L = ["### Second dataset: UNSW-NB15", "",
         f"Official training/testing split, early-stopped MLP, {runs.seed.nunique()} seeds (`python src/run_unsw.py`). Rare-class cells show recall / precision.", "",
         "| Strategy | Train acc | Test acc | Test macro-F1 | " + " | ".join(f"{c}: R / P" for c in rare) + " |", "|---|---|---|---|" + "---|" * len(rare)]
    for st in order:
        pm = "" if pd.isna(sd.loc[st, "macro_f1"]) else " ± " + f3(sd.loc[st, "macro_f1"])
        L.append(f"| {st} | {f3(g.loc[st, 'train_acc'])} | {f3(g.loc[st, 'test_acc'])} | {f3(g.loc[st, 'macro_f1'])}{pm} | " +
                 " | ".join(f"{f3(g.loc[st, f'R_{c}'])} / {f3(g.loc[st, f'P_{c}'])}" for c in rare) + " |")
    L += ["", f"- **Rebalancing did not raise macro-F1 on this dataset.** No handling: {f3(g.loc['none', 'macro_f1'])}; class weights {f3(g.loc['class_weight', 'macro_f1'])}, oversampling {f3(g.loc['oversample', 'macro_f1'])}, SMOTE {f3(g.loc['smote', 'macro_f1'])} (seed-to-seed spread about ±{f3(sd.macro_f1.mean())}). This differs from NSL-KDD.",
          f"- **Test accuracy and Normal recall fall with rebalancing.** Test accuracy is {f3(g.loc['none', 'test_acc'])} with no handling and {f3(g.loc[others, 'test_acc'].min())}–{f3(g.loc[others, 'test_acc'].max())} with it; Normal recall falls from {f3(g.loc['none', 'R_Normal'])} to {f3(g.loc[others, 'R_Normal'].min())}–{f3(g.loc[others, 'R_Normal'].max())}.",
          f"- **Rare-class recall rises while precision collapses.** `Worms` recall goes from {f3(g.loc['none', 'R_Worms'])} to {rg('R', 'Worms')} and precision from {f3(g.loc['none', 'P_Worms'])} to {rg('P', 'Worms')}; `Backdoor` recall from {f3(g.loc['none', 'R_Backdoor'])} to {rg('R', 'Backdoor')} and precision from {f3(g.loc['none', 'P_Backdoor'])} to {rg('P', 'Backdoor')}."]
    hp = f"{U}/unsw_heldout_runs.csv"
    if os.path.exists(hp):
        h = pd.read_csv(hp)
        per = h.groupby(["held_out", "method"]).mean(numeric_only=True)
        ov = h.groupby(["seed", "method"]).mean(numeric_only=True)
        gg, ss = ov.groupby("method").mean(), ov.groupby("method").std()
        mah, ms, iso = gg.loc["mahalanobis"], gg.loc["max-softmax"], gg.loc["isolation forest"]
        assert mah.auroc_all < 0.55 and iso.auroc_all < 0.5 and ms.auroc_all > 0.7 and mah.flag_rate_unseen < mah.flag_rate_seen, "UNSW held-out wording needs revising"
        L += ["", "Leave-one-category-out on the training file (each category removed from training, then compared with fresh rows of the remaining categories). Cells: AUROC / share flagged at validation thresholds.", "",
              "| Held-out category | n | Mahalanobis | Max-softmax | Isolation Forest |", "|---|---|---|---|---|"]
        for t in h.drop_duplicates("held_out").held_out:
            cell = lambda m: f"{f3(per.loc[(t, m), 'auroc_all'])} / {pct(per.loc[(t, m), 'flag_rate_unseen'])}"
            L.append(f"| {t} | {int(h[h.held_out == t].n_unseen.iloc[0])} | {cell('mahalanobis')} | {cell('max-softmax')} | {cell('isolation forest')} |")
        L += ["", f"- **The distance-based result does not carry over.** Averaged over categories, Mahalanobis AUROC is {f3(mah.auroc_all)} ± {f3(ss.loc['mahalanobis', 'auroc_all'])} (0.5 is chance; below 0.5 means held-out rows score as *less* novel than fresh seen rows) and it flags {pct(mah.flag_rate_unseen)} of held-out rows against {pct(mah.flag_rate_seen)} of fresh seen rows. Isolation Forest is below chance ({f3(iso.auroc_all)}).",
              f"- **Max-softmax is the only score clearly above chance** (AUROC {f3(ms.auroc_all)} ± {f3(ss.loc['max-softmax', 'auroc_all'])}; it flags {pct(ms.flag_rate_unseen)} of held-out rows at {pct(ms.flag_rate_seen)} false alarms).",
              "- **Possible reasons (not tested):** features are min-max scaled and heavy-tailed, so distances can be dominated by a few extreme rows; chi-squared selection keeps features that separate the *known* classes and may discard those that would reveal a new category; and categories that resemble normal or other attack traffic sit inside dense regions.",
              f"- **Limits.** Six categories held out one at a time, {h.seed.nunique()} seeds. The official test file has no unseen categories, so this question can only be asked inside the training file."]
    L += ["", _footer(info, "results/unsw/")]
    return "\n".join(L)


def main_table_block():
    rows, _, _ = main_table_rows()
    head = "| Model | Strategy | Train acc | Test acc | Test macro-F1 | R2L recall | U2R recall | U2R precision |\n|---|---|---|---|---|---|---|---|"
    return head + "\n" + "\n".join(rows.values())


def _mk(name):
    return (f"<!-- {name}:START (generated by src/render_readme.py; do not edit by hand) -->", f"<!-- {name}:END -->")


BLOCKS = {"OPENSET": dict(start=ro.START, end=ro.END, fn=ro.render, inline=False),
          "MAIN": dict(start=_mk("MAIN")[0], end=_mk("MAIN")[1], fn=main_table_block, inline=False),
          "SMOTE": dict(start=_mk("SMOTE")[0], end=_mk("SMOTE")[1], fn=smote_sentence, inline=True),
          "HELDOUT": dict(start=_mk("HELDOUT")[0], end=_mk("HELDOUT")[1], fn=render_heldout, inline=False),
          "UNSW": dict(start=_mk("UNSW")[0], end=_mk("UNSW")[1], fn=render_unsw, inline=False)}


def main():
    p = os.path.join(ROOT, "README.md")
    s = open(p, encoding="utf-8").read()
    for name, b in BLOCKS.items():
        a, e = b["start"], b["end"]
        assert a in s and e in s, f"README is missing the {name} markers"
        i, j = s.index(a), s.index(e)
        s = s[:i] + a + ("" if b["inline"] else "\n") + b["fn"]() + ("" if b["inline"] else "\n") + s[j:]
    open(p, "w", encoding="utf-8").write(s)
    print("README generated blocks regenerated:", ", ".join(BLOCKS))


if __name__ == "__main__":
    main()