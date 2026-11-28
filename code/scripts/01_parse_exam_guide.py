"""Study 1, step 1: parse the SAA-C03 exam guide PDF into knowledge/skill statements.

Usage: python 01_parse_exam_guide.py <guide.pdf> <out_dir>
Writes saa_c03_items.csv (item_id, domain, task, kind, text, task_title) and guide_text.txt.
"""
import re, sys, os
import pandas as pd
import pypdf

HDR = "AWS Certified Solutions Architect - Associate Exam Guide (SAA-C03)"
LIG = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi"}


def clean(s):
    for k, v in LIG.items():
        s = s.replace(k, v)
    return s


def parse(pdf_path):
    rd = pypdf.PdfReader(pdf_path)
    txt = "\n".join(f"=====PAGE {i+1}=====\n" + (p.extract_text() or "") for i, p in enumerate(rd.pages))
    txt = clean(txt)
    items, tasks = [], {}
    dom = task = kind = cur = None
    start = False
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("=====PAGE") or s == HDR:
            continue
        if re.match(r"^(Task \d\.\d|Content Domain \d|Introduction|Content outline|Target candidate).* \d+$", s) \
                and re.search(r"\s\d+$", s) and not s.endswith(")"):
            continue                                   # running footer
        m = re.match(r"^Content Domain (\d): (.+)$", s)
        if m:
            dom = int(m.group(1)); start = True; cur = None; continue
        if s.startswith("Technologies and Concepts") and start and task and task.startswith("4") and len(items) > 50:
            break
        m = re.match(r"^Task (\d\.\d): (.+)$", s)
        if m and start:
            task = m.group(1); tasks[task] = m.group(2); kind = None; cur = None; continue
        if s in ("Knowledge of:", "Skills in:"):
            kind = "K" if s.startswith("K") else "S"; cur = None; continue
        if s == "Tasks":
            kind = None; continue
        if not start or kind is None:
            continue
        if s.startswith("\u2022 "):
            cur = {"domain": dom, "task": task, "kind": kind, "text": s[2:]}; items.append(cur)
        elif cur and s:
            cur["text"] += " " + s
    df = pd.DataFrame(items)
    df["text"] = df.text.str.replace(r"\s+", " ", regex=True)
    df["item_id"] = "T" + df.task + "-" + df.kind + df.groupby(["task", "kind"]).cumcount().add(1).astype(str).str.zfill(2)
    tasks["3.4"] = "Determine high-performing and/or scalable network architectures"
    tasks["3.5"] = "Determine high-performing data ingestion and transformation solutions"
    df["task_title"] = df.task.map(tasks)
    return df[["item_id", "domain", "task", "kind", "text", "task_title"]], txt


if __name__ == "__main__":
    df, txt = parse(sys.argv[1])
    os.makedirs(sys.argv[2], exist_ok=True)
    df.to_csv(os.path.join(sys.argv[2], "saa_c03_items.csv"), index=False)
    open(os.path.join(sys.argv[2], "guide_text.txt"), "w", encoding="utf-8").write(txt)
    print(len(df), "statements;", df.kind.value_counts().to_dict())
