"""Daily summary of the anonymous CollemBot usage log (private Hugging Face dataset).

Usage (after `hf auth login` with an account that can read the dataset):
    python summarise_usage.py MichaWehrli/collembot-usage
    python summarise_usage.py --folder path/to/downloaded/usage     (local copy instead)
Writes nothing to the dataset. Prints one row per day (UTC):
app starts, analyses by client (browser / script / other), images and analysis minutes.
AI-assisted: Claude (Opus 5.5), 2026-10-29.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(folder: Path):
    rows = []
    for f in sorted(folder.rglob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", nargs="?", help="dataset id, e.g. MichaWehrli/collembot-usage")
    ap.add_argument("--folder", help="read a local folder instead of downloading")
    args = ap.parse_args()
    if args.folder:
        folder = Path(args.folder)
    elif args.dataset:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(repo_id=args.dataset, repo_type="dataset"))
    else:
        ap.error("give a dataset id or --folder")

    days = defaultdict(lambda: {"starts": 0, "browser": 0, "script": 0, "other": 0,
                                "images": 0, "seconds": 0, "errors": 0})
    for r in load(folder):
        d = days[str(r.get("time_utc", ""))[:10]]
        if r.get("event") == "startup":
            d["starts"] += 1
        elif r.get("event") == "analysis":
            d[r.get("client") if r.get("client") in ("browser", "script") else "other"] += 1
            d["images"] += max(int(r.get("images") or 0), 0)
            d["seconds"] += int(r.get("seconds") or 0)
            d["errors"] += r.get("status") != "ok"

    head = f"{'day (UTC)':<11}{'starts':>7}{'browser':>9}{'script':>8}{'other':>7}{'images':>8}{'min':>7}{'errors':>8}"
    print(head)
    tot = defaultdict(int)
    for day in sorted(days):
        d = days[day]
        for k, v in d.items():
            tot[k] += v
        print(f"{day:<11}{d['starts']:>7}{d['browser']:>9}{d['script']:>8}{d['other']:>7}"
              f"{d['images']:>8}{d['seconds'] / 60:>7.1f}{d['errors']:>8}")
    print(f"{'total':<11}{tot['starts']:>7}{tot['browser']:>9}{tot['script']:>8}{tot['other']:>7}"
          f"{tot['images']:>8}{tot['seconds'] / 60:>7.1f}{tot['errors']:>8}")


if __name__ == "__main__":
    main()
