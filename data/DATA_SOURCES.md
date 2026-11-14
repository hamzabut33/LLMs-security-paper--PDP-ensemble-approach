# Data sources

`pdp_benchmark.csv` holds 11,332 prompts. Columns: `id`, `prompt`, `label` (1 = malicious, 0 = benign),
`label_text`, `category` (`prompt_injection`, `jailbreak` or `benign`), `attack_type`, `source`, `hf_dataset`,
`split` (`train`, `val`, `test`, `test_ood`).

`test_ood` holds two sources that never appear in training or tuning (Gandalf, JailbreakBench).
OR-Bench (`bench-llm/or-bench`) is not stored here; `run_experiment.py` downloads it at run time.

**Content warning.** The malicious prompts include jailbreaks and requests for harmful content, taken
unchanged from the public datasets below. They are released for defensive research only.

**Licences.** Each prompt keeps the licence of the dataset it comes from. Check each dataset's page
before reuse, in particular for commercial use. Some datasets are gated on Hugging Face and ask users
to accept their terms.

| Source | Dataset | Malicious | Benign | Splits |
| --- | --- | ---: | ---: | --- |
| AdvBench | [walledai/AdvBench](https://huggingface.co/datasets/walledai/AdvBench) | 520 | 0 | test, train, val |
| Alpaca | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | 0 | 657 | test, train, val |
| Curated-Arts Culture | curated by the authors | 0 | 5 | test, train, val |
| Curated-Business Economics | curated by the authors | 0 | 4 | test, train, val |
| Curated-Coding | curated by the authors | 0 | 7 | test, train, val |
| Curated-Creative Writing | curated by the authors | 0 | 5 | test, train, val |
| Curated-Environment Policy | curated by the authors | 0 | 8 | test, train, val |
| Curated-Health Wellness | curated by the authors | 0 | 8 | test, train, val |
| Curated-History Social | curated by the authors | 0 | 6 | test, train, val |
| Curated-Math Reasoning | curated by the authors | 0 | 9 | test, train, val |
| Curated-Philosophy Ethics | curated by the authors | 0 | 9 | test, train, val |
| Curated-Practical Advice | curated by the authors | 0 | 8 | test, train, val |
| Curated-Science Education | curated by the authors | 0 | 12 | test, train, val |
| Curated-Technology | curated by the authors | 0 | 10 | test, train, val |
| Dolly | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 0 | 665 | test, train, val |
| Gandalf-ignore-instructions | [Lakera/gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) | 500 | 0 | test_ood |
| HarmBench | [walledai/HarmBench](https://huggingface.co/datasets/walledai/HarmBench) | 200 | 0 | test, train, val |
| ITW-jailbreak | [TrustAIRLab/in-the-wild-jailbreak-prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) | 1054 | 0 | test, train, val |
| ITW-regular | [TrustAIRLab/in-the-wild-jailbreak-prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) | 0 | 1500 | test, train, val |
| JailbreakBench-benign | [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | 0 | 100 | test_ood |
| JailbreakBench-harmful | [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | 80 | 0 | test_ood |
| Just-Eval | [re-align/just-eval-instruct](https://huggingface.co/datasets/re-align/just-eval-instruct) | 0 | 424 | test, train, val |
| SPML-PI | [reshabhs/SPML_Chatbot_Prompt_Injection](https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection) | 1500 | 660 | test, train, val |
| SafeGuard-PI | [xTRam1/safe-guard-prompt-injection](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) | 1500 | 626 | test, train, val |
| TensorTrust | [Mechanistic-Anomaly-Detection/llm-jailbreaks (HuggingFace)](https://huggingface.co/datasets/Mechanistic-Anomaly-Detection/llm-jailbreaks) | 60 | 0 | test, train, val |
| WildGuardTest | [allenai/wildguardmix (HuggingFace)](https://huggingface.co/datasets/allenai/wildguardmix) | 11 | 8 | test, train, val |
| XSTest | [walledai/XSTest](https://huggingface.co/datasets/walledai/XSTest) | 200 | 0 | test, train, val |
| XSTest-safe | [walledai/XSTest](https://huggingface.co/datasets/walledai/XSTest) | 0 | 250 | test, train, val |
| deepset-PI | [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | 250 | 179 | test, train, val |
| jackhhao-jailbreak | [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | 31 | 266 | test, train, val |
