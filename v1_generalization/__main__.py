"""Command line entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import SESSIONS, download, load_recording
from .selectivity import dprime_from_svd, summarize
from .decoding import PAIR_NAMES, population_features, transfer, within_session
from .plots import plot_results


def analyze(data_dir: Path, output_dir: Path, components: int | None = None, threshold: float = .6,
            position_limit: float = 40, task: str = "stimulus", stride: int = 10,
            sessions=SESSIONS):
    """Run original selectivity comparisons and exploratory decoder analyses."""
    output_dir.mkdir(parents=True, exist_ok=True)
    neurons, samples, within, skipped = [], {}, [], []
    for session in sessions:
        print(f"Processing {session.name}")
        r = load_recording(data_dir, session, components)
        contrasts = [(0, 2), (0, 3)] if session.name.endswith("_test") else [(0, 2)]
        for contrast in contrasts:
            neurons.append(dprime_from_svd(r, contrast, position_limit))
            name = session.name + ("_novel" if contrast[1] == 3 else "")
            try:
                sample = population_features(r, contrast, position_limit, task, stride=stride)
                sample.name = name
                samples[name] = sample
                within.append(within_session(sample))
            except ValueError as exc:
                skipped.append({"session": name, "reason": str(exc)})
        del r
    neuron_table = pd.concat(neurons, ignore_index=True)
    summary = summarize(neuron_table, threshold)
    pairs = (*PAIR_NAMES, ("sup_after", "sup_test"), ("unsup_after", "unsup_test"),
             ("sup_after", "sup_test_novel"), ("unsup_after", "unsup_test_novel"),
             ("sup_after", "unsup_test_novel"), ("unsup_after", "sup_test_novel"))
    transfers = pd.DataFrame([transfer(samples[a], samples[b]) for a, b in pairs if a in samples and b in samples])
    within_table = pd.concat(within, ignore_index=True) if within else pd.DataFrame()
    neuron_table.to_csv(output_dir / "neuron_selectivity.csv", index=False)
    summary.to_csv(output_dir / "regional_selectivity.csv", index=False)
    within_table.to_csv(output_dir / "within_session_glm.csv", index=False)
    transfers.to_csv(output_dir / "cross_session_glm.csv", index=False)
    pd.DataFrame(skipped, columns=["session", "reason"]).to_csv(output_dir / "skipped_decoders.csv", index=False)
    plot_results(neuron_table, summary, transfers, output_dir / "figures")
    return summary, within_table, transfers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="Download original Figshare files")
    dl.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    dl.add_argument("--include-example", action="store_true")
    an = sub.add_parser("analyze", help="Compute selectivity and exploratory decoder metrics")
    an.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    an.add_argument("--output-dir", type=Path, default=Path("outputs/stimulus"))
    an.add_argument("--components", type=int, default=None, help="Number of supplied SVD components (default: all)")
    an.add_argument("--threshold", type=float, default=.6)
    an.add_argument("--position-limit", type=float, default=40)
    an.add_argument("--task", choices=["stimulus", "lick"], default="stimulus")
    an.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    if args.command == "download":
        download(args.data_dir, include_example=args.include_example)
    else:
        analyze(args.data_dir, args.output_dir, args.components, args.threshold,
                args.position_limit, args.task, args.stride)


if __name__ == "__main__":
    main()
