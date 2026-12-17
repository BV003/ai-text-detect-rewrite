import argparse
import csv
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAGE_BASE = "https://huggingface.co/datasets/yaful/MAGE/resolve/main"

MAGE_FILES = {
    "train": "train.csv",
    "valid": "valid.csv",
    "test": "test.csv",
    "test_ood_gpt": "test_ood_set_gpt.csv",
    "test_ood_gpt_para": "test_ood_set_gpt_para.csv",
}

MAGE_SIZES = {
    "train": 50000,
    "valid": 10000,
    "test": 10000,
    "test_ood_gpt": None,
    "test_ood_gpt_para": None,
}

MAGE_DOMAINS = [
    "sci_gen", "cmv", "yelp", "xsum", "tldr", "eli5", "wp", "roct", "hswag", "squad",
    "cnn", "imdb", "pubmed", "dialogsum",
]

MAGE_MODELS = [
    "opt_iml_max_1.3b", "text-davinci-003", "text-davinci-002", "gpt-3.5-trubo",
    "opt_iml_30b", "opt_125m", "opt_350m", "opt_1.3b", "opt_2.7b", "opt_6.7b",
    "opt_13b", "opt_30b", "flan_t5_small", "flan_t5_base", "flan_t5_large",
    "flan_t5_xl", "flan_t5_xxl", "gpt_neox", "bloom_7b", "llama_65B", "llama_30B",
    "llama_13B", "llama_7B", "GLM130B", "gpt_j", "t0_3b", "t0_11b",
    "gpt4", "gpt3", "chatgpt",
]

RAID_BASE = "https://huggingface.co/api/datasets/liamdugan/raid/parquet/raid/train"

RAID_COLUMNS = ["id", "model", "domain", "attack", "generation"]

MIN_WORDS = 20
SLACK = 1.1  # oversample reservoirs so enough rows survive dedupe


def download(url, dst, workers=None):
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {dst.name}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(dst)
    return dst


def download_raid(raw_dir):
    raid_dir = raw_dir / "raid"
    listing = json.load(urllib.request.urlopen(RAID_BASE))
    paths = []
    for url in listing:
        name = url.split("/")[-1]
        paths.append((url, raid_dir / name))
    todo = [(u, p) for u, p in paths if not (p.exists() and p.stat().st_size > 0)]
    if todo:
        print(f"downloading {len(todo)} raid shards")
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda t: download(*t), todo))
    return [p for _, p in paths]


def text_id(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def norm_key(text):
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()[:16]


def long_enough(text):
    return len(text.split()) >= MIN_WORDS


def dedupe(rows, get_text, used, limit=None):
    """Keep rows whose normalized text is not in `used` (updated in place), up to `limit`."""
    out = []
    for row in rows:
        k = norm_key(get_text(row))
        if k in used:
            continue
        used.add(k)
        out.append(row)
        if limit is not None and len(out) == limit:
            break
    return out


MAGE_PREFIXES = ["machine_continuation_", "machine_topical_"]

LLAMA_ALIASES = {"7B": "llama_7B", "13B": "llama_13B", "30B": "llama_30B", "65B": "llama_65B"}


def parse_mage_src(src):
    for domain in MAGE_DOMAINS:
        if src.startswith(domain + "_"):
            rest = src[len(domain) + 1:]
            if rest == "human":
                return domain, "human"
            for prefix in MAGE_PREFIXES:
                if rest.startswith(prefix):
                    model = rest[len(prefix):]
                    return domain, LLAMA_ALIASES.get(model, model)
            return domain, rest
    if src.endswith("_human"):
        return src[:-6], "human"
    return src, "unknown"


def stream_mage(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if long_enough(row["text"]):
                yield row["text"], int(row["label"]), row["src"]


def reservoir_by_label(path, target, rng, used):
    pools = {0: [], 1: []}
    quota = int(target // 2 * SLACK)
    seen = {0: 0, 1: 0}
    for text, label, src in stream_mage(path):
        seen[label] += 1
        pool = pools[label]
        if len(pool) < quota:
            pool.append((text, label, src))
        else:
            j = rng.randrange(seen[label])
            if j < quota:
                pool[j] = (text, label, src)
    return sum((dedupe(pools[l], lambda r: r[0], used, target // 2) for l in (0, 1)), [])


def take_all_mage(path):
    return [row for row in stream_mage(path)]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_manifest(manifest_dir, name, rows):
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / f"{name}.txt").write_text("\n".join(r["id"] for r in rows) + "\n")


def report(name, rows):
    labels = defaultdict(int)
    for r in rows:
        labels[r["label"]] += 1
    print(f"{name:20s} {len(rows):7d} rows  labels={dict(labels)}")


def build_mage_split(rows, name, out_dir, manifest_dir, subset):
    rng = random.Random(0)
    rng.shuffle(rows)
    out = []
    for text, label, src in rows:
        domain, generator = parse_mage_src(src)
        out.append({
            "id": text_id(text),
            "text": text,
            "label": 1 - label,
            "subset": subset,
            "src": src,
            "generator": generator,
            "domain": domain,
            "attack": "none",
        })
    write_jsonl(out_dir / f"{name}.jsonl", out)
    write_manifest(manifest_dir, name, out)
    report(name, out)


def raid_rows(paths):
    import pyarrow.parquet as pq
    for path in paths:
        table = pq.read_table(path, columns=RAID_COLUMNS)
        cols = [table.column(c).to_pylist() for c in RAID_COLUMNS]
        for i, text in enumerate(cols[4]):
            if not text or not long_enough(text):
                continue
            yield cols[0][i], cols[1][i], cols[2][i], cols[3][i], text


def raid_reservoir(paths, keep, quota, rng):
    pools = defaultdict(list)
    seen = defaultdict(int)
    for rid, model, domain, attack, text in raid_rows(paths):
        if not keep(model, attack):
            continue
        label = 0 if model == "human" else 1
        key = (label, attack, domain) if label == 0 else (label, attack, domain, model)
        seen[key] += 1
        pool = pools[key]
        if len(pool) < quota:
            pool.append((rid, model, domain, attack, text))
        else:
            j = rng.randrange(seen[key])
            if j < quota:
                pool[j] = (rid, model, domain, attack, text)
    return pools


def raid_balance(pools, per_label, rng, used):
    by_label = defaultdict(list)
    for key, rows in pools.items():
        by_label[key[0]].extend(rows)
    picked = []
    for label in sorted(by_label):
        rows = by_label[label]
        rng.shuffle(rows)
        picked.extend(dedupe(rows, lambda r: r[4], used, per_label))
    return picked


def build_raid_split(pools, name, out_dir, manifest_dir, subset, per_label, rng, used):
    picked = raid_balance(pools, per_label, rng, used)
    out = []
    for rid, model, domain, attack, text in picked:
        out.append({
            "id": rid,
            "text": text,
            "label": 0 if model == "human" else 1,
            "subset": subset,
            "src": model,
            "generator": model,
            "domain": domain,
            "attack": attack,
        })
    out.sort(key=lambda r: r["id"])
    write_jsonl(out_dir / f"{name}.jsonl", out)
    write_manifest(manifest_dir, name, out)
    report(name, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--raid-quota", type=int, default=3000)
    p.add_argument("--raid-per-label", type=int, default=8000)
    args = p.parse_args()

    root = Path(args.root).resolve()
    raw_dir = root / "data" / "raw"
    out_dir = root / "data" / "processed"
    manifest_dir = root / "splits" / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    # train/valid/test are mutually deduped; each extra eval set is deduped against
    # them and itself only (the two MAGE OOD sets share their human texts).
    core = set()
    for name in MAGE_FILES:
        used = core if MAGE_SIZES[name] is not None else set(core)
        path = download(f"{MAGE_BASE}/{MAGE_FILES[name]}", raw_dir / MAGE_FILES[name])
        if MAGE_SIZES[name] is None:
            rows = dedupe(take_all_mage(path), lambda r: r[0], used)
        else:
            rows = reservoir_by_label(path, MAGE_SIZES[name], rng, used)
        build_mage_split(rows, name, out_dir, manifest_dir, f"mage_{name}")

    shards = download_raid(raw_dir)
    used = set(core)
    ood = raid_reservoir(shards, lambda m, a: a == "none", args.raid_quota, rng)
    build_raid_split(ood, "raid_ood", out_dir, manifest_dir, "raid_ood", args.raid_per_label, rng, used)
    used = set(core)
    adv = raid_reservoir(shards, lambda m, a: a != "none", args.raid_quota, rng)
    build_raid_split(adv, "raid_attack", out_dir, manifest_dir, "raid_attack", args.raid_per_label, rng, used)


if __name__ == "__main__":
    main()
