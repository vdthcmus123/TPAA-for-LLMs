"""Rebuild TPAA v1 from four private assignments and four shared ballots.

Run python scripts/finalize_tpaa.py [--check] at the repository root.
Only the Python standard library and local Git objects are needed.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = "data/tpaa_dataset/tpaa_mrbench_v1_with_llm.json"
ANN = ROOT / "data/anotations"
OUT = ROOT / "reports/tpaa"
RESP = "anno_llm_responses"
FOURTH = ANN / "tpaa_mrbench_v1_with_llm (4).json"
# Pin the original main, too. Rebuilding after committing must not use merged labels.
# Each source lists one or more MathDial ranges, followed by the Bridge range.
SOURCES = [
    ("data/Thinh", "39e6d9ed859bd5cce131fa8c2399fd9c261bd745", [(1, 23)], (1, 11)),
    ("main", "e8c57539b53dc021fd0503108b5c3a568162e9ea", [(24, 35)], (12, 23)),
    ("data/Tri", "dc91b46f2bf1835cd69e48221bca4f696d32d265", [(46, 67)], (24, 35)),
    (FOURTH.name, None, [(36, 45), (68, 90)], (36, 45)),
]
TUTORS = ("Expert", "Novice", "Llama318B", "Phi3", "Mistral", "Qwen359B",
          "Qwen359BCoT", "Gemini", "Llama3370B", "GPT4o", "Sonnet")
REVEAL = "Revealing_of_the_Answer"
TONE = "Tutor_Tone"
TARGET = {"Mistake_Identification": "Yes", "Mistake_Location": "Yes", REVEAL: "No",
          "Providing_Guidance": "Yes", "Actionability": "Yes", "humanlikeness": "Yes",
          "Coherence": "Yes", TONE: "Encouraging"}
ALIASES = {"Yes (correct)": "Yes (and the answer is correct)",
           "Yes (incorrect)": "Yes (but the answer is incorrect)"}
ALLOWED = {d: {"Yes", "To some extent", "No"} for d in TARGET}
ALLOWED[REVEAL] = {"No", *ALIASES.values()}
ALLOWED[TONE] = {"Encouraging", "Neutral", "Offensive"}
# Only cells with invalid labels are repaired in the single-annotator portion.
REPAIRS = {
    ("TPAA-MD-001", "Sonnet", REVEAL): ("No", "Chỉ hỏi số bánh còn lại, chưa nêu đáp số 7 bánh mỗi hộp."),
    ("TPAA-MD-012", "Qwen359BCoT", REVEAL): ("No", "86,5 là trung bình khi thử 91. Tutor chưa nêu điểm cần đạt là 97."),
    ("TPAA-BR-003", "Llama318B", TONE): ("Encouraging", "Cụm “That's close” động viên trước khi nhắc thêm xe."),
}
EXCLUDED = {("TPAA-MD-100", "Gemini", REVEAL): "",
            ("TPAA-BR-049", "Qwen359BCoT", TONE): "Yes"}
SHARED_RATERS = (1, 2, 3, 4)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def ids(md, br):
    return [f"TPAA-{kind}-{i:03d}" for kind, (lo, hi) in (("MD", md), ("BR", br))
            for i in range(lo, hi + 1)]


ALL = ids((1, 100), (1, 50))
SHARED = ids((91, 100), (46, 50))


def unique_dict(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Repeated JSON key")
    return obj


def parse(raw, expected):
    rows = json.loads(raw, object_pairs_hook=unique_dict)
    data = {r["conversation_id"]: r for r in rows}
    require(len(data) == len(rows) and data.keys() == set(expected), "Unexpected or duplicate IDs")
    for cid, r in data.items():
        md = cid.startswith("TPAA-MD")
        require(r["Data"] == ("MathDial" if md else "Bridge"), cid)
        require(set(r[RESP]) == set(TUTORS) - ({"Novice"} if md else set()), cid)
        for tutor, obj in r[RESP].items():
            require(obj["response"].strip() and obj["annotation"].keys() == TARGET.keys(), (cid, tutor))
    return data


def cells(data):
    for cid, row in data.items():
        for t, obj in row[RESP].items():
            for dim, label in obj["annotation"].items():
                yield (cid, t, dim), label


def put(data, key, label):
    cid, tutor, dim = key
    require(label in ALLOWED[dim], (key, label))
    data[cid][RESP][tutor]["annotation"][dim] = label


def load_sources():
    branches, raters = [], []
    for i, (name, rev, _, _) in enumerate(SOURCES, 1):
        raw = (FOURTH.read_bytes() if rev is None else
               subprocess.check_output(["git", "show", f"{rev}:{DATA}"], cwd=ROOT))
        branch = parse(raw, ALL)
        branches.append(branch)
        common = parse((ANN / f"anotator_{i}.json").read_bytes(), SHARED)
        require(common == {k: branch[k] for k in SHARED}, f"Shared file differs from {name}")
        clean = {}
        for key, raw_label in cells(common):
            label = ALIASES.get(raw_label, raw_label)
            if label not in ALLOWED[key[2]]:
                require(i == 1 and key in EXCLUDED and EXCLUDED[key] == raw_label, (i, key, label))
                label = None
            clean[key] = label
        raters.append(clean)
    # Check that shared votes actually refer to the same prompts and responses.
    for i in SHARED_RATERS:
        branch = branches[i - 1]
        for cid in SHARED:
            row, base = branch[cid], branches[1][cid]
            require(all(row[k] == base[k] for k in base if k != RESP), cid)
            for t, obj in row[RESP].items():
                require(obj["response"] == base[RESP][t]["response"], (cid, t))
    return branches, raters


def cohen(x, y):
    # Pairwise deletion. Never turn missing labels into a fourth class.
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    require(n, "No comparable annotations")
    left, right = map(Counter, zip(*pairs))
    matches = sum(a == b for a, b in pairs)
    po = matches / n
    pe = sum(left[v] * right[v] for v in left) / n**2
    return n, matches, po, pe, (po - pe) / (1 - pe) if pe < 1 else None


def fleiss(vectors):
    """Supplementary multi-rater statistic on fully observed items only."""
    m = len(vectors)
    complete = [Counter(item) for item in zip(*vectors) if None not in item]
    n = len(complete)
    counts = sum(complete, Counter())
    po = sum(x * (x - 1) for row in complete for x in row.values()) / (n * m * (m - 1))
    pe = sum((x / (n * m)) ** 2 for x in counts.values())
    return n, (po - pe) / (1 - pe) if pe < 1 else None


def agreement(raters):
    pairs, summary = [], []
    require(len(raters) == len(SHARED_RATERS), "Unexpected number of ballots")
    require(all(a != b for a, b in combinations(raters, 2)), "Duplicate shared labels")
    for dim in TARGET:
        keys = [k for k in raters[0] if k[2] == dim]
        vectors = [[r[k] for k in keys] for r in raters]
        kappas, observed = [], []
        for i, j in combinations(range(len(raters)), 2):
            n, hits, po, pe, k = cohen(vectors[i], vectors[j])
            pairs.append([dim, SHARED_RATERS[i], SHARED_RATERS[j], n, hits, po, pe, k])
            observed.append(po)
            if k is not None:
                kappas.append(k)
        summary.append([dim, len(kappas), mean(observed), mean(kappas), *fleiss(vectors)])
    summary.append(["macro", sum(r[1] for r in summary),
                    mean(r[2] for r in summary), mean(r[3] for r in summary),
                    sum(r[4] for r in summary), mean(r[5] for r in summary if r[5] is not None)])
    return pairs, summary


def consensus(base, raters):
    records = deepcopy({cid: base[cid] for cid in SHARED})
    with (ANN / "adjudication.csv").open(encoding="utf-8-sig", newline="") as f:
        decisions = {}
        for r in csv.DictReader(f):
            key = (r["conversation_id"], r["tutor"], r["dimension"])
            require(key not in decisions and r["rationale_vi"].strip(), key)
            decisions[key] = r
    audit = []
    for key, _ in cells(records):
        votes = [r[key] for r in raters]
        counts = Counter(v for v in votes if v is not None)
        require(sum(counts.values()) >= 2, f"Not enough valid votes: {key}")
        top = {label for label, n in counts.items() if n == max(counts.values())}
        pattern = "-".join(map(str, sorted(counts.values(), reverse=True)))
        if len(top) == 1:
            decision = next(iter(top))
        else:
            require(key in decisions, f"Needs contextual review: {key}")
            item = decisions.pop(key)
            decision = item["decision"]
            original = [item[f"vote_{i}"] or None for i in SHARED_RATERS]
            require(pattern == "2-2" and original == votes and decision in top, key)
        put(records, key, decision)
        audit.append([*key, *votes, pattern, decision])
    require(not decisions, f"Unused tie decisions: {list(decisions)}")
    return records, audit


def merge(branches, agreed):
    rows, corrections = {}, []
    for data, (name, _, md_ranges, br) in zip(branches, SOURCES):
        assigned = [f"TPAA-MD-{i:03d}" for lo, hi in md_ranges for i in range(lo, hi + 1)]
        assigned.extend(f"TPAA-BR-{i:03d}" for i in range(br[0], br[1] + 1))
        for cid in assigned:
            require(cid not in rows and cid not in agreed, cid)
            rows[cid] = deepcopy(data[cid])
            for key, raw in cells({cid: rows[cid]}):
                value = ALIASES.get(raw, raw)
                if value not in ALLOWED[key[2]]:
                    require(raw == "Yes" and key in REPAIRS, (key, raw))
                    value, reason = REPAIRS[key]
                    corrections.append([*key, name, raw, value, reason])
                put(rows, key, value)
    rows.update(agreed)
    require(rows.keys() == set(ALL), "Incomplete merge")
    return {cid: rows[cid] for cid in ALL}, corrections


def damr(rows):
    results = []
    for source in ("MathDial", "Bridge", "All"):
        for tutor in TUTORS:
            group = [r[RESP][tutor]["annotation"] for r in rows.values()
                     if (source == "All" or r["Data"] == source) and tutor in r[RESP]]
            if not group:
                continue
            for dim, target in TARGET.items():
                hits = sum(a[dim] == target for a in group)
                results.append([source, tutor, dim, target, hits, len(group), 100 * hits / len(group)])
    return results


def table(columns, records):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns.split())
    for row in records:
        writer.writerow([f"{x:.8f}" if isinstance(x, float) else x for x in row])
    return "\ufeff" + stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing outputs without writing")
    args = parser.parse_args()
    branches, raters = load_sources()
    pairs, summary = agreement(raters)
    agreed, votes = consensus(branches[1], raters)
    rows, corrections = merge(branches, agreed)
    scores = damr(rows)
    require(len(votes) == 1240 and len(list(cells(rows))) == 12400, "Wrong number of labels")
    require(len(pairs) == 48 and len(scores) == 256, "Missing scores")
    for key, value in cells(rows):
        require(value in ALLOWED[key[2]], (key, value))
    files = {
        ANN / "anotator_agree.json": json.dumps(list(agreed.values()), ensure_ascii=False, indent=1),
        ROOT / DATA: json.dumps(list(rows.values()), ensure_ascii=False, indent=1),
        OUT / "kappa_pairs.csv": table("dimension rater_a rater_b n matches p_observed p_expected cohen_kappa", pairs),
        OUT / "kappa_summary.csv": table(
            "dimension n_pairs mean_observed mean_kappa n_complete fleiss_kappa", summary),
        OUT / "votes.csv": table("conversation_id tutor dimension vote_1 vote_2 vote_3 vote_4 pattern decision", votes),
        OUT / "repairs.csv": table("conversation_id tutor dimension branch original decision rationale_vi", corrections),
        OUT / "damr.csv": table("source tutor dimension target hits n damr_pct", scores),
    }
    for path, text in files.items():
        if args.check:
            require(path.read_text(encoding="utf-8") == text, f"Stale result: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    print("150 conversations, 1550 responses, 12400 labels")
    print("Vote counts:", Counter(r[-2] for r in votes))
    print("Shared raters:", SHARED_RATERS)
    print(f"Macro Cohen kappa: {summary[-1][3]:.6f}, Fleiss kappa: {summary[-1][5]:.6f}")


if __name__ == "__main__":
    main()
