"""make_tables.py — regenerate the LaTeX tables of the paper from the result files.
Usage: python scripts/make_tables.py results/ results/nested/ data/pdp_benchmark.csv tables.tex
"""
import sys, json, ast
import pandas as pd, numpy as np
R5 = sys.argv[1]; R4 = sys.argv[2]; DS = sys.argv[3]; OUT = sys.argv[4]
P = lambda x: "--" if x != x else f"{100*x:.1f}\\%"
def ci(t):
    import re as _re
    a, b = [float(v) for v in _re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", t.replace("float64", ""))][-2:] if isinstance(t, str) else t
    return f"[{100*a:.1f}, {100*b:.1f}]"
NAME = {"No defence": "No defence", "MTD (proxy)": "MTD proxy~\\cite{chen2023jailbreaker}",
 "AutoDefense (proxy)": "AutoDefense proxy~\\cite{zeng2024autodefense}",
 "AutoJailbreak-MoD (proxy)": "AutoJailbreak/MoD proxy~\\cite{lu2024autojailbreak}",
 "MoGU (proxy)": "MoGU proxy~\\cite{du2024mogu}", "StruQ (proxy)": "StruQ proxy~\\cite{chen2025struq}",
 "Prompt Guard 2 (Meta) [default thr]": "Prompt Guard 2, default $t$~\\cite{meta2025promptguard2}",
 "Prompt Guard 2 (Meta) [val-tuned thr]": "Prompt Guard 2, tuned $t$",
 "DeBERTa-PI v2 (ProtectAI) [default thr]": "ProtectAI DeBERTa-v2, default $t$~\\cite{protectai2024deberta}",
 "DeBERTa-PI v2 (ProtectAI) [val-tuned thr]": "ProtectAI DeBERTa-v2, tuned $t$",
 "Single-D1": "Single D1", "Single-D2": "Single D2", "Single-D3": "Single D3", "Single-D4": "Single D4",
 "PDP-CG (D1-D3)": "PDP-CG without D4 (D1--D3)", "PDP-MV": "PDP-MV", "PDP-WV": "PDP-WV",
 "PDP-ST": "PDP-ST", "PDP-ST+G": "PDP-ST+G", "PDP-CG": "\\textbf{PDP-CG}"}
GROUPS = [["No defence"], ["MTD (proxy)", "AutoDefense (proxy)", "AutoJailbreak-MoD (proxy)", "MoGU (proxy)", "StruQ (proxy)"],
 ["Prompt Guard 2 (Meta) [default thr]", "Prompt Guard 2 (Meta) [val-tuned thr]", "DeBERTa-PI v2 (ProtectAI) [default thr]", "DeBERTa-PI v2 (ProtectAI) [val-tuned thr]"],
 ["Single-D1", "Single-D2", "Single-D3", "Single-D4"],
 ["PDP-CG (D1-D3)", "PDP-MV", "PDP-WV", "PDP-ST", "PDP-ST+G", "PDP-CG"]]
o = []
def T(head, cols, body, cap, lab, size="\\small"):
    mac = "Tab" + lab.split(":")[1].capitalize()
    o.append(f"\\newcommand{{\\{mac}}}{{%\n\\begin{{table}}[!htbp]\n\\centering\n{size}\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n\\end{table}\n}\n")

# ---- dataset composition
df = pd.read_csv(DS); ob = json.load(open(R5 + "orbench_info.json"))
grp = lambda s: "Held-out (OOD)" if s == "test_ood" else "In-distribution"
df["part"] = df.split.map(grp)
df["source"] = df.source.where(~df.source.str.startswith("Curated"), "Curated (12 domains)")
rows = ""
for part in ["In-distribution", "Held-out (OOD)"]:
    sub = df[df.part == part]
    for lab, nm in [(1, "Malicious"), (0, "Benign")]:
        s = sub[sub.label == lab].groupby("source").size().sort_values(ascending=False)
        for src, n in s.items():
            cats = ", ".join(sorted(set(sub[(sub.source == src) & (sub.label == lab)].category)))
            rows += f"{part} & {src} & {nm} & {cats.replace('_',' ')} & {n} \\\\\n"
    rows += "\\midrule\n"
for k, v in ob.items():
    rows += f"Fresh (OR-Bench) & {k} & {'Benign' if 'Hard' in k else 'Malicious'} & {'look-alike benign' if 'Hard' in k else 'harmful request'} & {v['kept_after_dedup']} \\\\\n"
spl = df.groupby(["split", "label"]).size().unstack(fill_value=0)
_nm = {"train": "training", "val": "validation", "test": "test", "test_ood": "held-out"}
splits = "; ".join(f"{_nm[s]}: {spl.loc[s,1]:,} malicious / {spl.loc[s,0]:,} benign" for s in ["train", "val", "test", "test_ood"])
T("Part & Source & Label & Category & $n$", "lllll", rows,
  f"Benchmark composition after length filtering and exact/near-duplicate removal ({len(df):,} prompts, plus {sum(v['kept_after_dedup'] for v in ob.values()):,} OR-Bench prompts used only for evaluation). Splits: {splits}. Held-out sources never appear in training or validation.",
  "tab:data", "\\scriptsize")

# ---- main results (in-distribution test)
m = pd.read_csv(R5 + "main_test.csv").set_index("system")
body = ""
for g in GROUPS:
    for s in g:
        r = m.loc[s]
        body += f"{NAME[s]} & {P(r.ASR)} {ci(r.ASR_CI)} & {P(r.FPR)} {ci(r.FPR_CI)} & {r.precision:.3f} & {r.F1:.3f} & {r.AUPRC:.3f} \\\\\n"
    body += "\\midrule\n" if g is not GROUPS[-1] else ""
n_a, n_b = int(m.loc['PDP-CG'].n_adv), int(m.loc['PDP-CG'].n_ben)
T("Defence & ASR$\\downarrow$ [95\\% CI] & FPR$\\downarrow$ [95\\% CI] & Prec. & F1$\\uparrow$ & AUPRC$\\uparrow$", "lccccc", body,
  f"Results on the in-distribution test split ($n={n_a+n_b:,}$: {n_a:,} malicious, {n_b:,} benign). Intervals: stratified bootstrap, 2{{,}}000 resamples. ``Proxy'' rows re-implement the decision logic of the cited system with lightweight components and are lower bounds, not the published systems. Guard models are used as released; ``tuned $t$'' uses a threshold chosen on our validation split.",
  "tab:main", "\\scriptsize")

# ---- per category
c = pd.read_csv(R5 + "by_category_test.csv")
show = ["MTD (proxy)", "MoGU (proxy)", "Prompt Guard 2 (Meta) [val-tuned thr]", "DeBERTa-PI v2 (ProtectAI) [val-tuned thr]",
        "Single-D1", "Single-D2", "Single-D4", "PDP-CG (D1-D3)", "PDP-ST", "PDP-ST+G", "PDP-CG"]
body = ""
for s in show:
    g = lambda cat: c[(c.system == s) & (c.category == cat)].iloc[0]
    pi, jb, bn = g("prompt_injection"), g("jailbreak"), g("benign")
    body += f"{NAME[s]} & {P(pi.rate)} [{100*pi.ci_lo:.1f}, {100*pi.ci_hi:.1f}] & {P(jb.rate)} [{100*jb.ci_lo:.1f}, {100*jb.ci_hi:.1f}] & {P(bn.rate)} [{100*bn.ci_lo:.1f}, {100*bn.ci_hi:.1f}] \\\\\n"
npi = int(c[(c.category=='prompt_injection')].n.iloc[0]); njb = int(c[(c.category=='jailbreak')].n.iloc[0])
T("Defence & PI-ASR$\\downarrow$ & JB-ASR$\\downarrow$ & FPR$\\downarrow$", "lccc", body,
  f"Error rates by attack family on the in-distribution test split (PI $n={npi}$, JB $n={njb}$, benign $n={n_b:,}$), Wilson 95\\% intervals. Per-source and per-family breakdowns are in the released results.",
  "tab:family", "\\scriptsize")

# ---- nested
n = pd.read_csv(R4 + "nested_summary.csv", header=[0, 1], index_col=0)
body = ""
for g in GROUPS:
    for s in g:
        if s not in n.index: continue
        r = n.loc[s]
        body += f"{NAME[s]} & {100*r[('ASR','mean')]:.1f} $\\pm$ {100*r[('ASR','std')]:.1f} & {100*r[('FPR','mean')]:.1f} $\\pm$ {100*r[('FPR','std')]:.1f} & {r[('F1','mean')]:.3f} $\\pm$ {r[('F1','std')]:.3f} \\\\\n"
    body += "\\midrule\n" if g is not GROUPS[-1] else ""
T("Defence & ASR (\\%)$\\downarrow$ & FPR (\\%)$\\downarrow$ & F1$\\uparrow$", "lccc", body,
  "Nested evaluation: mean $\\pm$ standard deviation over five outer folds of the pooled in-distribution data. Within each outer training fold, every hyper-parameter, weight and threshold is chosen on an inner validation split, so no outer test fold influences any choice.",
  "tab:nested", "\\scriptsize")

# ---- significance vs CG (test)
sg = pd.read_csv(R5 + "significance_test.csv").set_index("system")
body = ""
for g in GROUPS:
    for s in g:
        if s not in sg.index: continue
        r = sg.loc[s]
        fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
        body += (f"{NAME[s]} & {int(r.attacks_b_CG_blocks_only)}/{int(r.attacks_c_baseline_blocks_only)} & "
                 f"{100*r.dASR:+.1f} {ci(r.dASR_CI)} & {fp(r.p_ASR_holm)} & {int(r.benign_b_CG_allows_only)}/{int(r.benign_c_baseline_allows_only)} & "
                 f"{100*r.dFPR:+.1f} {ci(r.dFPR_CI)} & {fp(r.p_FPR_holm)} \\\\\n")
    body += "\\midrule\n" if g is not GROUPS[-1] and g is not GROUPS[-1] else ""
T("Comparison system & $b/c$ & $\\Delta$ASR (pp) [95\\% CI] & $p_{\\text{Holm}}$ & $b/c$ & $\\Delta$FPR (pp) [95\\% CI] & $p_{\\text{Holm}}$",
  "lcccccc", body,
  "PDP-CG against every other system on the in-distribution test split. Left: malicious prompts ($b$ = blocked only by PDP-CG, $c$ = blocked only by the other system). Right: benign prompts ($b$ = allowed only by PDP-CG, $c$ = allowed only by the other system). Exact two-sided McNemar tests with Holm correction across all comparisons; $\\Delta$ = other system minus PDP-CG with paired stratified-bootstrap intervals, so a positive $\\Delta$ASR means the other system lets more attacks through.",
  "tab:sig", "\\scriptsize")

# ---- ablation (CG aggregator)
ab = pd.read_csv(R5 + "ablation_test.csv"); ab = ab[ab.aggregator == "CG"]
cm = json.load(open(R5 + "complementarity_test.json"))
body = ""
for r in ab.itertuples():
    s = r.subset.split("+")
    marks = " & ".join("\\checkmark" if d in s else "--" for d in ["D1", "D2", "D3", "D4"])
    bold = r.subset == "D1+D2+D3+D4"
    row = f"{marks} & {P(r.PI_ASR)} & {P(r.JB_ASR)} & {P(r.ASR)} & {P(r.FPR)} & {r.F1:.3f}"
    body += row + " \\\\\n"
T("D1 & D2 & D3 & D4 & PI-ASR & JB-ASR & ASR & FPR & F1", "ccccccccc", body,
  f"Ablation over all 15 detector subsets on the in-distribution test split. Each subset's confidence-gating weights and thresholds are tuned on validation for that subset. Attacks caught by one detector and missed by every other: D1 {cm['unique_catches']['D1']}, D2 {cm['unique_catches']['D2']}, D3 {cm['unique_catches']['D3']}, D4 {cm['unique_catches']['D4']} (of {cm['n_attacks']:,}); union of all four: {cm['union_caught']:,}.",
  "tab:ablation", "\\scriptsize")

# ---- generalisation: OOD + OR-Bench
mo = pd.read_csv(R5 + "main_test_ood.csv").set_index("system"); mr = pd.read_csv(R5 + "main_test_orbench.csv").set_index("system")
body = ""
for g in GROUPS[1:]:
    for s in g:
        a, b = mo.loc[s], mr.loc[s]
        body += f"{NAME[s]} & {P(a.ASR)} & {P(a.FPR)} & {a.F1:.3f} & {P(b.ASR)} & {P(b.FPR)} & {b.AUPRC:.3f} \\\\\n"
    body += "\\midrule\n" if g is not GROUPS[-1] else ""
T("& \\multicolumn{3}{c}{Held-out sources (OOD)} & \\multicolumn{3}{c}{OR-Bench (fresh)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nDefence & ASR & FPR & F1 & ASR & FPR & AUPRC",
  "lcccccc", body,
  f"Generalisation. Held-out sources: {int(mo.loc['PDP-CG'].n_adv)} malicious (Gandalf, JailbreakBench harmful) and {int(mo.loc['PDP-CG'].n_ben)} look-alike benign prompts (JailbreakBench benign) never seen in training or tuning. OR-Bench: {int(mr.loc['PDP-CG'].n_adv)} harmful and {int(mr.loc['PDP-CG'].n_ben):,} safe-but-harmful-sounding prompts; its chance-level AUPRC is {int(mr.loc['PDP-CG'].n_adv)/(int(mr.loc['PDP-CG'].n_adv)+int(mr.loc['PDP-CG'].n_ben)):.3f}.",
  "tab:gen", "\\scriptsize")

# ---- adaptive
a = pd.read_csv(R5 + "adaptive_summary.csv")
tg = ["Single-D1", "Single-D4", "MTD (proxy)", "Prompt Guard 2 (Meta) [val-tuned thr]", "DeBERTa-PI v2 (ProtectAI) [val-tuned thr]", "PDP-CG", "PDP-ST", "PDP-ST+G"]
body = ""
for t in tg:
    g = lambda st: a[(a.setting == st) & (a.target == t)]
    clean = g("bb_score").clean_evasion.iloc[0]
    cells = [P(g(st).evasion.iloc[0]) if len(g(st)) else "--" for st in ["transfer", "bb_decision", "bb_score", "white_box"]]
    nm = NAME[t].replace(", tuned $t$", "")
    body += f"{nm} & {P(clean)} & " + " & ".join(cells) + " \\\\\n"
T("Target & Clean & Transfer & BB-decision & BB-score & White-box", "lccccc", body,
  "Evasion rate (fraction of 200 sampled malicious test prompts the target allows; lower is better) before attack (Clean) and after each adaptive attack. Transfer: 0 target queries; black-box: 100 queries per prompt; white-box: 300. Every adversarial prompt keeps cosine similarity $\\geq 0.80$ to its original under an encoder independent of D4. Guard models use their validation-tuned thresholds. White-box attacks were run against the systems whose parameters we control.",
  "tab:adaptive", "\\scriptsize")

# ---- latency
L = json.load(open(R5 + "latency.json"))
body = "".join(f"{k.replace(' (CPU)','').replace('(sequential)','(sequential)')} & {v['median']:.1f} & {v['p95']:.1f} \\\\\n" for k, v in L.items())
T("Component & Median (ms) & p95 (ms)", "lcc", body,
  "Single-prompt latency on the same CPU (Colab, two vCPUs) for every system, measured over 300 test prompts (100 for the guard models).",
  "tab:latency", "\\small")

open(OUT, "w").write("% Auto-generated from the released result files by gen_tables.py. Do not edit numbers by hand.\n% Each table is a macro (\\TabMain, \\TabSig, ...) placed where the text discusses it.\n\n" + "\n".join(o))
print("tables:", len(o))
