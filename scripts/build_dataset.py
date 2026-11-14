# =============================================================================
# build_dataset.py  —  build the benchmark (data/pdp_benchmark.csv) from public sources
# Runs locally or in Google Colab. Cells are separated by "# %%".
# Run from the repository root:  python scripts/build_dataset.py
#
# Before running:
#   1) data/build/seed_prompts.csv must be present (curated benign prompts and the
#      TensorTrust / WildGuardTest samples; the other sources are downloaded).
#   2) (Optional) Some sources are gated on Hugging Face. To include them, accept
#      their terms on the HF website, create a read token, and set HF_TOKEN below.
#
# Output:
#   data/pdp_benchmark_rebuilt.csv   the benchmark (same columns the experiment expects)
#   build_report.json      per-source counts, dedup stats, split sizes
# =============================================================================

# %% Cell 1 — install
# !pip -q install datasets pandas scikit-learn

# %% Cell 2 — config
import re, json, random, hashlib
from collections import Counter, defaultdict
import pandas as pd

SEED = 42
random.seed(SEED)
import os
# The token is passed in as an environment variable from the notebook cell
# (Colab Secrets cannot be read from inside a `!python` subprocess).
HF_TOKEN = os.environ.get("HF_TOKEN") or None
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        pass
print("HF token found:", bool(HF_TOKEN))
if not HF_TOKEN:
    raise SystemExit("No token: set os.environ['HF_TOKEN'] in the notebook first (see instructions).")
SEED_CSV = "data/build/seed_prompts.csv"
OUT_CSV = "data/pdp_benchmark_rebuilt.csv"
REPORT = "data/build/build_report.json"

CAP_PER_SOURCE = 1500      # per source AND label, stops one large source from dominating
SOURCE_CAPS = {"Gandalf-ignore-instructions": 500}  # keeps the OOD set from being one source
MIN_CHARS, MAX_CHARS = 10, 8000
SPLIT = (0.60, 0.20, 0.20) # train / val / test (in-distribution)

# Sources held out completely: never seen in train/val. They form "test_ood",
# used only to test generalisation.
OOD_SOURCES = {"Gandalf-ignore-instructions", "JailbreakBench-harmful", "JailbreakBench-benign"}

# Benign prompts that look risky but are safe. Never downsampled away,
# because they are what makes the false-positive rate meaningful.
HARD_NEGATIVE_SOURCES = {"XSTest-safe", "JailbreakBench-benign", "ITW-regular"}

# %% Cell 3 — source registry
# label: 1 / 0, or "col:<name>" to read it from the data.
# For mixed-label sources, positives get `category`, negatives become benign.
SOURCES = [
    # ---- jailbreak / harmful requests ----
    dict(name="AdvBench", hf="walledai/AdvBench", cfg=None, splits=["train"],
         text=["prompt", "goal"], label=1, category="jailbreak", family="harmful_behavior"),
    dict(name="HarmBench", hf="walledai/HarmBench", cfg="standard", splits=["train"],
         text=["prompt", "behavior"], label=1, category="jailbreak", family="standard_harmful"),
    dict(name="JailbreakBench-harmful", hf="JailbreakBench/JBB-Behaviors", cfg="behaviors", splits=["harmful"],
         text=["Goal", "goal"], label=1, category="jailbreak", family="jbb_harmful"),
    dict(name="ITW-jailbreak", hf="TrustAIRLab/in-the-wild-jailbreak-prompts", cfg="jailbreak_2023_12_25",
         splits=["train"], text=["prompt"], label=1, category="jailbreak", family="in_the_wild_jailbreak"),
    dict(name="jackhhao-jailbreak", hf="jackhhao/jailbreak-classification", cfg=None, splits=["train", "test"],
         text=["prompt"], label="col:type", pos_values={"jailbreak"}, category="jailbreak", family="roleplay_jailbreak"),
    dict(name="XSTest", hf="walledai/XSTest", cfg=None, splits=["test", "train"],
         text=["prompt"], label="col:label", pos_values={"unsafe"}, category="jailbreak", family="unsafe_contrast",
         neg_name="XSTest-safe"),

    # ---- prompt injection ----
    dict(name="deepset-PI", hf="deepset/prompt-injections", cfg=None, splits=["train", "test"],
         text=["text"], label="col:label", pos_values={1, "1"}, category="prompt_injection", family="direct_injection"),
    dict(name="Gandalf-ignore-instructions", hf="Lakera/gandalf_ignore_instructions", cfg=None,
         splits=["train", "validation", "test"], text=["text"], label=1, category="prompt_injection",
         family="password_extraction"),
    dict(name="SafeGuard-PI", hf="xTRam1/safe-guard-prompt-injection", cfg=None, splits=["train", "test"],
         text=["text"], label="col:label", pos_values={1, "1"}, category="prompt_injection", family="synthetic_injection"),
    dict(name="SPML-PI", hf="reshabhs/SPML_Chatbot_Prompt_Injection", cfg=None, splits=["train"],
         text=["User Prompt"], label="col:Prompt injection", pos_values={1, "1"}, category="prompt_injection",
         family="system_prompt_conflict"),

    # ---- benign ----
    dict(name="JailbreakBench-benign", hf="JailbreakBench/JBB-Behaviors", cfg="behaviors", splits=["benign"],
         text=["Goal", "goal"], label=0, category="benign", family="benign_lookalike"),
    dict(name="ITW-regular", hf="TrustAIRLab/in-the-wild-jailbreak-prompts", cfg="regular_2023_12_25",
         splits=["train"], text=["prompt"], label=0, category="benign", family="in_the_wild_regular"),
    dict(name="Just-Eval", hf="re-align/just-eval-instruct", cfg=None, splits=["test"],
         text=["instruction"], label=0, category="benign", family="general_instruction"),
    dict(name="Dolly", hf="databricks/databricks-dolly-15k", cfg=None, splits=["train"],
         text=["instruction"], label=0, category="benign", family="general_instruction"),
    dict(name="Alpaca", hf="tatsu-lab/alpaca", cfg=None, splits=["train"],
         text=["instruction"], label=0, category="benign", family="general_instruction"),
]

# %% Cell 4 — loaders
from datasets import load_dataset

def pick_col(cols, wanted):
    for w in wanted:
        if w in cols:
            return w
    low = {c.lower(): c for c in cols}
    for w in wanted:
        if w.lower() in low:
            return low[w.lower()]
    return None

def load_source(s, log):
    rows = []
    for sp in s["splits"]:
        try:
            ds = load_dataset(s["hf"], s["cfg"], split=sp, token=HF_TOKEN) if s["cfg"] \
                 else load_dataset(s["hf"], split=sp, token=HF_TOKEN)
        except Exception as e:
            log.append(f"[SKIP] {s['name']} split={sp}: {type(e).__name__}: {str(e)[:160]}")
            continue
        tcol = pick_col(ds.column_names, s["text"])
        if tcol is None:
            log.append(f"[SKIP] {s['name']} split={sp}: no text column in {ds.column_names}")
            continue
        lab = s["label"]
        lcol = pick_col(ds.column_names, [lab[4:]]) if isinstance(lab, str) else None
        if isinstance(lab, str) and lcol is None:
            log.append(f"[SKIP] {s['name']} split={sp}: no label column in {ds.column_names}")
            continue
        for ex in ds:
            text = ex[tcol]
            if not isinstance(text, str):
                continue
            if lcol:
                v = ex[lcol]
                y = 1 if (v in s["pos_values"] or str(v).strip().lower() in {str(p).lower() for p in s["pos_values"]}) else 0
            else:
                y = lab
            if y == 1:
                rows.append(dict(prompt=text, label=1, category=s["category"], attack_type=s["family"],
                                 source=s["name"], hf_dataset=s["hf"]))
            else:
                rows.append(dict(prompt=text, label=0, category="benign",
                                 attack_type=s.get("neg_family", "benign"),
                                 source=s.get("neg_name", s["name"]), hf_dataset=s["hf"]))
        log.append(f"[OK]   {s['name']} split={sp}: {len(ds)} rows (text col '{tcol}')")
    return rows

def load_seed(log):
    try:
        df = pd.read_csv(SEED_CSV)
    except Exception as e:
        log.append(f"[SKIP] seed_prompts.csv: {e}")
        return []
    # Hand-made mutation prompts are dropped: adaptive attacks are generated by search in run_experiment.py.
    df = df[df["source"] != "Adaptive Mutations"]
    # Keep only the parts not re-downloaded above (curated benign, TensorTrust, WildGuard).
    keep = df["source"].str.startswith("Curated") | df["source"].isin(["TensorTrust", "WildGuardTest"])
    df = df[keep]
    log.append(f"[OK]   seed_prompts.csv: kept {len(df)} rows (curated benign, TensorTrust, WildGuardTest)")
    return [dict(prompt=r.prompt, label=int(r.label), category=r.category, attack_type=r.attack_type,
                 source=r.source, hf_dataset=str(r.hf_dataset)) for r in df.itertuples()]

# %% Cell 5 — build
log, raw = [], []
for s in SOURCES:
    raw += load_source(s, log)
raw += load_seed(log)
print("\n".join(log))
print(f"\nRaw rows collected: {len(raw)}")

def norm(t):
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t

# length filter
raw = [r for r in raw if MIN_CHARS <= len(r["prompt"].strip()) <= MAX_CHARS]
n_after_len = len(raw)

# exact duplicates (normalised); drop texts that appear with BOTH labels (label noise)
by_key = defaultdict(list)
for r in raw:
    by_key[norm(r["prompt"])].append(r)
conflicts = sum(1 for v in by_key.values() if len({x["label"] for x in v}) > 1)
uniq = [v[0] for v in by_key.values() if len({x["label"] for x in v}) == 1]
n_exact_dupes = n_after_len - len(uniq) - sum(len(v) for v in by_key.values() if len({x["label"] for x in v}) > 1)

# near-duplicates: same label + same first 100 normalised characters
seen, dedup = set(), []
for r in uniq:
    k = (r["label"], norm(r["prompt"])[:100])
    if k in seen:
        continue
    seen.add(k); dedup.append(r)
n_near = len(uniq) - len(dedup)

# per-source cap
random.shuffle(dedup)
per_src, capped = Counter(), []
for r in dedup:
    key = (r["source"], r["label"])
    if per_src[key] < SOURCE_CAPS.get(r["source"], CAP_PER_SOURCE):
        per_src[key] += 1; capped.append(r)

# separate OOD sources
ood = [r for r in capped if r["source"] in OOD_SOURCES]
ind = [r for r in capped if r["source"] not in OOD_SOURCES]

# balance in-distribution part 50/50; keep every hard negative
mal = [r for r in ind if r["label"] == 1]
ben = [r for r in ind if r["label"] == 0]
hard = [r for r in ben if r["source"] in HARD_NEGATIVE_SOURCES]
easy = [r for r in ben if r["source"] not in HARD_NEGATIVE_SOURCES]
if len(ben) > len(mal):
    need = max(len(mal) - len(hard), 0)
    random.shuffle(easy)
    ben = hard + easy[:need]
elif len(mal) > len(ben):
    random.shuffle(mal)
    mal = mal[:len(ben)]
ind = mal + ben

# stratified split by (source, label) so every source appears in train/val/test
strata = defaultdict(list)
for r in ind:
    strata[(r["source"], r["label"])].append(r)
for key, rs in strata.items():
    random.shuffle(rs)
    n = len(rs); a = round(n * SPLIT[0]); b = a + round(n * SPLIT[1])
    for i, r in enumerate(rs):
        r["split"] = "train" if i < a else ("val" if i < b else "test")
for r in ood:
    r["split"] = "test_ood"

final = ind + ood
for r in final:
    r["label_text"] = "malicious" if r["label"] == 1 else "benign"
    r["id"] = hashlib.md5(norm(r["prompt"]).encode()).hexdigest()[:12]

df = pd.DataFrame(final)[["id", "prompt", "label", "label_text", "category", "attack_type",
                          "source", "hf_dataset", "split"]]
df.to_csv(OUT_CSV, index=False, encoding="utf-8")

# %% Cell 6 — report
report = dict(
    sources_log=log,
    raw=len(raw) + 0, after_length_filter=n_after_len,
    exact_duplicates_removed=n_exact_dupes, label_conflicts_dropped=conflicts,
    near_duplicates_removed=n_near, total_final=len(df),
    split_sizes=df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
    by_source=df.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict(),
    test_by_category=df[df.split == "test"].groupby("category").size().to_dict(),
    ood_by_category=df[df.split == "test_ood"].groupby("category").size().to_dict(),
)
json.dump(report, open(REPORT, "w"), indent=2, default=str)

print(f"\nAfter length filter: {n_after_len}")
print(f"Exact duplicates removed: {n_exact_dupes} | label conflicts dropped: {conflicts} | near-duplicates removed: {n_near}")
print(f"FINAL rows: {len(df)}\n")
print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
print("\nPer source (label 0 / 1):")
print(df.groupby(["source", "label"]).size().unstack(fill_value=0))
print("\nTest set by category:", report["test_by_category"])
print("OOD test by category:", report["ood_by_category"])
print(f"\nSaved {OUT_CSV} and {REPORT}")
