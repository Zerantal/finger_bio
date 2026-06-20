#!/usr/bin/env python3
"""Evaluate FT9201 match-dir outputs against simple diagnostic rules."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sample:
    dataset: str
    label: str
    probe: str
    accepted: bool
    inliers: int
    avg_hamming: float
    weighted_inliers: float
    geometry_score: float
    neighbor_consistency: float
    overlap_ratio: float
    residual_rms: float
    accepted_subtemplates: int = 0
    evidence_subtemplates: int = 0
    weighted_evidence: float = 0.0
    aggregate_score: float = 0.0


@dataclass
class Rule:
    name: str
    min_inliers: int = 0
    max_hamming: float = 9999.0
    min_weighted_inliers: float = 0.0
    min_geometry: float = 0.0
    min_neighbor: float = 0.0
    min_overlap: float = 0.0
    max_residual_rms: float = 9999.0
    min_accepted_subtemplates: int = 0
    min_evidence_subtemplates: int = 0
    min_weighted_evidence: float = 0.0
    min_aggregate_score: float = 0.0
    use_existing_accept: bool = False
    use_current_composite: bool = False

    def accepts(self, sample: Sample) -> bool:
        if self.use_existing_accept:
            return sample.accepted
        return (
            sample.inliers >= self.min_inliers
            and sample.avg_hamming <= self.max_hamming
            and sample.weighted_inliers >= self.min_weighted_inliers
            and sample.geometry_score >= self.min_geometry
            and sample.neighbor_consistency >= self.min_neighbor
            and sample.overlap_ratio >= self.min_overlap
            and sample.residual_rms <= self.max_residual_rms
            and sample.accepted_subtemplates >= self.min_accepted_subtemplates
            and sample.evidence_subtemplates >= self.min_evidence_subtemplates
            and sample.weighted_evidence >= self.min_weighted_evidence
            and sample.aggregate_score >= self.min_aggregate_score
        )

    def description(self) -> str:
        if self.use_existing_accept:
            return "existing match-dir accepted column"
        if self.use_current_composite:
            base = "current composite"
            extra = []
            if self.min_geometry:
                extra.append(f"geometry>={self.min_geometry:g}")
            if self.min_neighbor:
                extra.append(f"neighbor>={self.min_neighbor:g}")
            if self.min_overlap:
                extra.append(f"overlap>={self.min_overlap:g}")
            if self.min_accepted_subtemplates:
                extra.append(f"accepted_subtemplates>={self.min_accepted_subtemplates}")
            return base if not extra else f"{base} and {' and '.join(extra)}"

        parts = [
            f"inliers>={self.min_inliers}",
            f"hamming<={self.max_hamming:g}",
        ]
        if self.min_weighted_inliers:
            parts.append(f"weighted_inliers>={self.min_weighted_inliers:g}")
        if self.min_geometry:
            parts.append(f"geometry>={self.min_geometry:g}")
        if self.min_neighbor:
            parts.append(f"neighbor>={self.min_neighbor:g}")
        if self.min_overlap:
            parts.append(f"overlap>={self.min_overlap:g}")
        if self.max_residual_rms < 9999.0:
            parts.append(f"residual_rms<={self.max_residual_rms:g}")
        if self.min_accepted_subtemplates:
            parts.append(f"accepted_subtemplates>={self.min_accepted_subtemplates}")
        if self.min_evidence_subtemplates:
            parts.append(f"evidence_subtemplates>={self.min_evidence_subtemplates}")
        if self.min_weighted_evidence:
            parts.append(f"weighted_evidence>={self.min_weighted_evidence:g}")
        if self.min_aggregate_score:
            parts.append(f"aggregate_score>={self.min_aggregate_score:g}")
        return " and ".join(parts)


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value == "":
        return default
    return float(value)


def as_int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value == "":
        return default
    return int(float(value))


def parse_dataset_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split(":", 2)
    if len(parts) == 2:
        label, path = parts
        dataset = Path(path).name
    elif len(parts) == 3:
        label, dataset, path = parts
    else:
        raise ValueError(f"dataset spec must be label:path or label:name:path: {spec}")

    label = label.lower()
    if label in {"same", "genuine", "positive", "pos"}:
        label = "same"
    elif label in {"wrong", "impostor", "imposter", "negative", "neg"}:
        label = "wrong"
    else:
        raise ValueError(f"unknown label {label!r}; use same or wrong")
    return label, dataset, Path(path)


def load_subtemplates(match_dir: Path) -> dict[str, dict[str, str]]:
    path = match_dir / "subtemplate-scores.csv"
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as fp:
        return {row["probe"]: row for row in csv.DictReader(fp)}


def load_samples(label: str, dataset: str, match_dir: Path) -> list[Sample]:
    best_path = match_dir / "best-matches.csv"
    if not best_path.exists():
        raise FileNotFoundError(f"{best_path} does not exist")

    subtemplates = load_subtemplates(match_dir)
    samples = []
    with best_path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            sub = subtemplates.get(row["probe"], {})
            samples.append(
                Sample(
                    dataset=dataset,
                    label=label,
                    probe=row["probe"],
                    accepted=row.get("accepted") == "yes",
                    inliers=as_int(row, "ransac_inliers"),
                    avg_hamming=as_float(row, "avg_inlier_hamming", 9999.0),
                    weighted_inliers=as_float(row, "weighted_inliers"),
                    geometry_score=as_float(row, "geometry_score"),
                    neighbor_consistency=as_float(row, "neighbor_consistency"),
                    overlap_ratio=as_float(row, "overlap_ratio"),
                    residual_rms=as_float(row, "residual_rms", 9999.0),
                    accepted_subtemplates=as_int(sub, "accepted_subtemplates"),
                    evidence_subtemplates=as_int(sub, "evidence_subtemplates"),
                    weighted_evidence=as_float(sub, "weighted_evidence"),
                    aggregate_score=as_float(sub, "aggregate_score"),
                )
            )
    return samples


def current_composite_accepts(sample: Sample) -> bool:
    return (
        (sample.inliers >= 5 and sample.avg_hamming <= 32.0)
        or (sample.inliers >= 4 and sample.avg_hamming <= 16.0)
        or (sample.inliers >= 3 and sample.avg_hamming <= 12.0)
    )


def generate_rules() -> list[Rule]:
    rules = [
        Rule("existing_accept", use_existing_accept=True),
        Rule("current_composite", use_current_composite=True),
        Rule("composite_geometry_50", min_geometry=50.0, use_current_composite=True),
        Rule("composite_geometry_55", min_geometry=55.0, use_current_composite=True),
        Rule("composite_neighbor_50", min_neighbor=0.50, use_current_composite=True),
        Rule("composite_overlap_50", min_overlap=0.50, use_current_composite=True),
    ]

    # Fill in current composite rules via special names in evaluate_rule.
    for min_inliers in [2, 3, 4, 5]:
        for max_hamming in [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 24.0, 32.0]:
            for min_geometry in [0.0, 45.0, 50.0, 55.0, 60.0, 65.0]:
                for min_neighbor in [0.0, 0.25, 0.50, 0.60, 0.75]:
                    for min_weighted in [0.0, 0.5, 1.0, 1.5, 2.0]:
                        rules.append(
                            Rule(
                                name="grid",
                                min_inliers=min_inliers,
                                max_hamming=max_hamming,
                                min_geometry=min_geometry,
                                min_neighbor=min_neighbor,
                                min_weighted_inliers=min_weighted,
                            )
                        )

    for min_accepted_subtemplates in [1, 2, 3]:
        for min_geometry in [0.0, 50.0, 55.0, 60.0]:
            rules.append(
                Rule(
                    name="subtemplate",
                    min_inliers=0,
                    max_hamming=9999.0,
                    min_accepted_subtemplates=min_accepted_subtemplates,
                    min_geometry=min_geometry,
                )
            )

    return rules


def rule_accepts(rule: Rule, sample: Sample) -> bool:
    if rule.use_current_composite:
        if not current_composite_accepts(sample):
            return False
        return rule.accepts(sample)
    return rule.accepts(sample)


def evaluate_rule(rule: Rule, samples: list[Sample]) -> dict[str, str]:
    same = [s for s in samples if s.label == "same"]
    wrong = [s for s in samples if s.label == "wrong"]
    true_accepts = sum(1 for s in same if rule_accepts(rule, s))
    false_rejects = len(same) - true_accepts
    false_accepts = sum(1 for s in wrong if rule_accepts(rule, s))
    true_rejects = len(wrong) - false_accepts
    accepted_wrong = [
        f"{s.dataset}/{s.probe}"
        for s in wrong
        if rule_accepts(rule, s)
    ]
    accepted_same_by_dataset: dict[str, int] = {}
    total_same_by_dataset: dict[str, int] = {}
    for sample in same:
        total_same_by_dataset[sample.dataset] = total_same_by_dataset.get(sample.dataset, 0) + 1
        if rule_accepts(rule, sample):
            accepted_same_by_dataset[sample.dataset] = accepted_same_by_dataset.get(sample.dataset, 0) + 1

    return {
        "rule": rule.name,
        "description": rule.description(),
        "true_accepts": str(true_accepts),
        "false_rejects": str(false_rejects),
        "false_accepts": str(false_accepts),
        "true_rejects": str(true_rejects),
        "same_total": str(len(same)),
        "wrong_total": str(len(wrong)),
        "same_accept_rate": f"{true_accepts / len(same):.4f}" if same else "0.0000",
        "wrong_accept_rate": f"{false_accepts / len(wrong):.4f}" if wrong else "0.0000",
        "same_by_dataset": ";".join(
            f"{name}:{accepted_same_by_dataset.get(name, 0)}/{total}"
            for name, total in sorted(total_same_by_dataset.items())
        ),
        "accepted_wrong": ";".join(accepted_wrong[:20]),
    }


def row_sort_key(row: dict[str, str]) -> tuple[int, int, int, str]:
    return (
        int(row["false_accepts"]),
        -int(row["true_accepts"]),
        int(row["false_rejects"]),
        row["description"],
    )


def write_report(path: Path, samples: list[Sample], rows: list[dict[str, str]], top: int) -> None:
    same = [s for s in samples if s.label == "same"]
    wrong = [s for s in samples if s.label == "wrong"]
    with path.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 score evaluation\n")
        fp.write("=======================\n\n")
        fp.write(f"samples: {len(samples)}\n")
        fp.write(f"same: {len(same)}\n")
        fp.write(f"wrong: {len(wrong)}\n\n")
        fp.write("datasets:\n")
        for label in ["same", "wrong"]:
            counts: dict[str, int] = {}
            for sample in samples:
                if sample.label == label:
                    counts[sample.dataset] = counts.get(sample.dataset, 0) + 1
            for name, count in sorted(counts.items()):
                fp.write(f"- {label}:{name}: {count}\n")

        fp.write("\ntop_rules:\n")
        for row in rows[:top]:
            fp.write(
                f"- false_accepts={row['false_accepts']} "
                f"true_accepts={row['true_accepts']}/{row['same_total']} "
                f"false_rejects={row['false_rejects']} "
                f"rule={row['description']} "
                f"same_by_dataset={row['same_by_dataset']}\n"
            )

        fp.write("\nfrontier_by_false_accepts:\n")
        for false_accepts in range(0, 4):
            bucket = [row for row in rows if int(row["false_accepts"]) == false_accepts]
            if not bucket:
                continue
            best = bucket[0]
            fp.write(
                f"- false_accepts={false_accepts}: "
                f"true_accepts={best['true_accepts']}/{best['same_total']} "
                f"rule={best['description']} "
                f"same_by_dataset={best['same_by_dataset']}\n"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="+",
        help="Dataset spec as label:path or label:name:path. Labels: same, wrong.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("captures/score-eval"))
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    samples: list[Sample] = []
    for spec in args.datasets:
        label, dataset, path = parse_dataset_spec(spec)
        samples.extend(load_samples(label, dataset, path))

    rules = generate_rules()
    rows = [evaluate_rule(rule, samples) for rule in rules]
    rows = sorted(rows, key=row_sort_key)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "score-rules.csv"
    fieldnames = [
        "rule",
        "description",
        "true_accepts",
        "false_rejects",
        "false_accepts",
        "true_rejects",
        "same_total",
        "wrong_total",
        "same_accept_rate",
        "wrong_accept_rate",
        "same_by_dataset",
        "accepted_wrong",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report_path = args.output_dir / "score-report.txt"
    write_report(report_path, samples, rows, args.top)

    print(f"score evaluation complete: {args.output_dir}")
    print(f"wrote {csv_path}")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
