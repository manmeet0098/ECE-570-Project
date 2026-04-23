import os
import random
import json
from datasets import load_dataset
from openai import OpenAI
from math import comb

#Setup up the model, sample size, and random seed. seed is to make results reproducible.
MODEL = "gpt-4o-mini"
N     = 100
SEED  = 42
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# loading dataset
# Downloads ARC-Challenge automatically from HuggingFace and samples 100 questions. 
# The random.seed(42) before the sample means anyone running this gets the exact same 100 questions.

dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
random.seed(SEED)
samples = random.sample(list(dataset), N)

#Extracts the question string and formats the answer choices separately. Returns both independently so they can be selectively repeated.
def get_parts(item):
    choices = item["choices"]
    opts = "\n".join(f"{l}. {t}" for l, t in zip(choices["label"], choices["text"]))
    return item["question"], opts

#sends the prompt to the gpt model (i.e input prompt)
#temperature=0 Makes the model fully deterministic
#limiting tokens to 5 reduces any chance of reasoning
def ask(prompt):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Answer with only the letter A, B, C, or D. Do not reason."},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=5, temperature=0,
    )
    #parse response of model to extra strict character response as expected. ('B', 'B.', etc.)
    #used gpt to fix this return answer
    raw = r.choices[0].message.content.strip().upper()
    return next((c for c in raw if c in "ABCD"), "")

#Pad base_text with dots to match the token length of reference_text.
#Padding test we conduct.
def pad_to_length(s2, s1):
    extra = len(s2) - len(s1)
    return s1 + "\n\n" + ("." * max(extra, 1))

#Generate all prompts to test
#This is options followed by question in our string QUERY
def build_options_first(q, opts):
    base     = f"{opts}\n\nQuestion: {q}"
    full     = f"{opts}\n\nQuestion: {q}\n\n{opts}\n\nQuestion: {q}"
    q_only   = f"{opts}\n\nQuestion: {q}\n\nQuestion: {q}"
    o_only   = f"{opts}\n\nQuestion: {q}\n\n{opts}"
    padding  = pad_to_length(full, base)
    return base, full, q_only, o_only, padding

#This is question followed by options in our string QUERY
def build_question_first(q, opts):
    base     = f"Question: {q}\n\n{opts}"
    full     = f"Question: {q}\n\n{opts}\n\nQuestion: {q}\n\n{opts}"
    q_only   = f"Question: {q}\n\n{opts}\n\nQuestion: {q}"
    o_only   = f"Question: {q}\n\n{opts}\n\n{opts}"
    padding  = pad_to_length(full, base)
    return base, full, q_only, o_only, padding

#run the model for each options and check answers
def evaluate(ordering="options-first"):
    keys = ["Baseline", "Full Repeat", "Question-Only", "Options-Only", "Padding"]
    # Store per-question booleans for McNemar test
    #Creates a dictionary where each condition maps to an empty list that will store True/False for each question.
    results = {k: [] for k in keys}

    for item in samples:
        gold = item["answerKey"].strip().upper()
        q, opts = get_parts(item)

        if ordering == "options-first":
            base, full, q_only, o_only, pad = build_options_first(q, opts)
        else:
            base, full, q_only, o_only, pad = build_question_first(q, opts)

        for key, prompt in zip(keys, [base, full, q_only, o_only, pad]):
            results[key].append(ask(prompt) == gold)
    #dictionary of results for each ordering
    return results

def summarize(results, label):
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    baseline_acc = sum(results["Baseline"]) / N * 100
    for k, vals in results.items():
        acc   = sum(vals) / N * 100
        delta = f"Δ={acc - baseline_acc:+.1f}pp" if k != "Baseline" else "         "
        print(f"  {k:<20} {acc:.1f}%  {delta}")

def mcnemar_test(res_a, res_b, label_a, label_b):
    b = sum(1 for a, bb in zip(res_a, res_b) if a and not bb)
    c = sum(1 for a, bb in zip(res_a, res_b) if not a and bb)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        # One-sided tail under H0: X ~ Binomial(n, 0.5)
        # Use the more extreme side, then double for a two-sided exact p-value.
        p = sum(comb(n, k) * (0.5 ** n) for k in range(max(b, c), n + 1))
        p = min(p * 2, 1.0)  # two-sided
    print(f"\n  McNemar test: {label_a} vs {label_b}")
    print(f"    b={b}, c={c}, p-value={p:.4f}", end="  ")
    print("✓ significant (p<0.1)" if p < 0.1 else "✗ not significant")

#script
print("Running options-first conditions (5 conditions × 100 questions)...")
res_of = evaluate("options-first")
summarize(res_of, "Options-First Ordering")

print("\nRunning question-first conditions (5 conditions × 100 questions)...")
res_qf = evaluate("question-first")
summarize(res_qf, "Question-First Ordering")

#McNemar Tests
print(f"\n{'─'*55}")
print("  McNemar Significance Tests")
print(f"{'─'*55}")
mcnemar_test(res_of["Options-Only"], res_of["Full Repeat"],   "Options-Only", "Full Repeat  [options-first]")
mcnemar_test(res_qf["Options-Only"], res_qf["Full Repeat"],   "Options-Only", "Full Repeat  [question-first]")
mcnemar_test(res_of["Full Repeat"],  res_of["Padding"],       "Full Repeat",  "Padding      [options-first]")

#Saving results
raw = {
    "options_first": {k: [int(v) for v in vals] for k, vals in res_of.items()},
    "question_first": {k: [int(v) for v in vals] for k, vals in res_qf.items()},
}
with open("results_final.json", "w") as f:
    json.dump(raw, f, indent=2)
print("\nRaw per-question results saved to results_final.json")