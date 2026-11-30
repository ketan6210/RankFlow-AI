"""Parse MIND-small into article, interaction, and time-based split files."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def parse_time(value: str) -> str:
    return datetime.strptime(value, "%m/%d/%Y %I:%M:%S %p").isoformat()


def build(raw_dir: Path, output_dir: Path) -> None:
    train_dir = raw_dir / "MINDsmall_train"
    dev_dir = raw_dir / "MINDsmall_dev"
    if not train_dir.exists():
        raise FileNotFoundError("Expected data/raw/MINDsmall_train. Run scripts/download_data.sh or copy the dataset there.")
    output_dir.mkdir(parents=True, exist_ok=True)

    articles: dict[str, dict[str, str]] = {}
    folders = [train_dir] + ([dev_dir] if dev_dir.exists() else [])
    for folder in folders:
        with (folder / "news.tsv").open(encoding="utf-8") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) < 5:
                    continue
                article_id, category, subcategory, title, abstract = row[:5]
                url = row[5] if len(row) > 5 else ""
                articles[article_id] = {
                    "article_id": article_id, "category": category,
                    "subcategory": subcategory, "title": title, "abstract": abstract,
                    "url": url,
                }
    with (output_dir / "articles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(articles.values())).keys()))
        writer.writeheader(); writer.writerows(articles.values())

    interactions: list[dict[str, str | int]] = []
    histories: dict[str, set[str]] = defaultdict(set)
    sources = [("train", train_dir)] + ([('dev', dev_dir)] if dev_dir.exists() else [])
    for source, folder in sources:
        with (folder / "behaviors.tsv").open(encoding="utf-8") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) != 5:
                    continue
                impression_id, user_id, time_raw, history, impressions = row
                timestamp = parse_time(time_raw)
                histories[user_id].update(history.split())
                for item in impressions.split():
                    article_id, label = item.rsplit("-", 1)
                    interactions.append({"user_id": user_id, "article_id": article_id,
                                         "clicked": int(label), "timestamp": timestamp,
                                         "impression_id": impression_id, "source": source})
    interactions.sort(key=lambda x: str(x["timestamp"]))
    split_description = "official chronological MIND train/dev split"
    if not dev_dir.exists():
        # Split whole impressions, not individual rows, so candidates belonging to
        # one impression cannot leak across train and test.
        ordered_impressions = list(dict.fromkeys((str(x["timestamp"]), str(x["impression_id"])) for x in interactions))
        cutoff_index = max(1, int(len(ordered_impressions) * 0.8))
        test_impressions = set(ordered_impressions[cutoff_index:])
        for item in interactions:
            key = (str(item["timestamp"]), str(item["impression_id"]))
            item["source"] = "dev" if key in test_impressions else "train"
        split_description = "80/20 chronological impression split from MIND train"
    fields = ["user_id", "article_id", "clicked", "timestamp", "impression_id", "source"]
    for name, rows in (("interactions.csv", interactions),
                       ("train_interactions.csv", [x for x in interactions if x["source"] == "train"]),
                       ("test_interactions.csv", [x for x in interactions if x["source"] == "dev"])):
        with (output_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    with (output_dir / "users.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["user_id", "history"]); writer.writeheader()
        writer.writerows({"user_id": user, "history": " ".join(sorted(history))} for user, history in histories.items())
    evaluation_mode = "official_mind" if dev_dir.exists() else "chronological_full_catalog"
    stats = {"articles": len(articles), "users": len(histories), "interactions": len(interactions),
             "train_interactions": sum(x["source"] == "train" for x in interactions),
             "test_interactions": sum(x["source"] == "dev" for x in interactions),
             "split": split_description, "evaluation_mode": evaluation_mode,
             "official_dev_available": dev_dir.exists()}
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(); build(args.raw_dir, args.output_dir)
