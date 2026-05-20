import argparse
import json
import os
import time

from pretrained_face_comparator import PretrainedFaceComparator


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ensemble comparator on local LFW dataset.")
    parser.add_argument("--dataset", default="lfw_funneled", help="Path to LFW dataset root.")
    parser.add_argument("--max-persons", type=int, default=500, help="Max identities to sample.")
    parser.add_argument(
        "--positive-pairs-per-person",
        type=int,
        default=2,
        help="Positive pairs sampled per identity.",
    )
    parser.add_argument(
        "--negative-pairs",
        type=int,
        default=1500,
        help="Number of negative pairs sampled.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-save-calibration",
        action="store_true",
        help="Do not persist calibrated thresholds to disk.",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        raise FileNotFoundError(f"Dataset path not found: {args.dataset}")

    start = time.time()
    comparator = PretrainedFaceComparator()
    setup_time = time.time() - start

    print(f"Comparator initialized in {setup_time:.2f}s")
    print("Running benchmark...")

    bench_start = time.time()
    results = comparator.benchmark_on_lfw(
        dataset_path=args.dataset,
        max_persons=args.max_persons,
        positive_pairs_per_person=args.positive_pairs_per_person,
        negative_pairs=args.negative_pairs,
        seed=args.seed,
        persist_calibration=not args.no_save_calibration,
    )
    bench_time = time.time() - bench_start

    print(f"Benchmark completed in {bench_time:.2f}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
