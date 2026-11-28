"""Study 1, step 2: language-model coding of exam-guide statements (requires an LLM client).

The prompts used in the study are in data/alignment_coding/prompts.json. Implement call_llm()
for your provider; the study used two coders (Sonnet- and Opus-class models from one provider,
extended reasoning disabled), each run twice, and a third model as adjudicator.
Raw outputs from the study are released as raw_codes.json and raw_adjudication.json, so step 3
(03_alignment_analysis.py) can be rerun without any model access.
"""
import json, sys
import pandas as pd


def call_llm(prompt, model, max_tokens=4000):
    raise NotImplementedError("Connect your LLM client here and return the reply text.")


def batch_prompt(P, sub):
    lines = [f"{r.item_id} [Task {r.task}: {r.task_title}] ({'Knowledge of' if r.kind == 'K' else 'Skills in'}) {r.text}"
             for r in sub.itertuples()]
    return P["CODEBOOK"] + "\n" + P["FORMAT"] + "\n\nSTATEMENTS:\n" + "\n".join(lines)


if __name__ == "__main__":
    P = json.load(open(sys.argv[1]))           # prompts.json
    df = pd.read_csv(sys.argv[2])              # saa_c03_items.csv
    out = []
    for run in (1, 2):
        for coder, model in P["coders"].items():
            for b in range(0, len(df), P["batch_size"]):
                sub = df.iloc[b:b + P["batch_size"]]
                out.append({"coder": coder, "run": run, "batch": b // P["batch_size"],
                            "text": call_llm(batch_prompt(P, sub), model)})
    json.dump(out, open("raw_codes.json", "w"), indent=1)
    # adjudication: statements with any first-run disagreement between coders A and B are sent, with both
    # codings, to the adjudicator using P["ADJUDICATION"] (chunks of P["adj_chunk"] statements); the
    # replies are stored as raw_adjudication.json. 03_alignment_analysis.py then keeps the adjudicator's
    # value on disputed dimensions and the agreed value otherwise.
