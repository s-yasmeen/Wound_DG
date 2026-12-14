import argparse
from pathlib import Path
from wounddg.engine import run_evaluation

parser = argparse.ArgumentParser(description="Evaluate a WoundDG checkpoint")
parser.add_argument("--manifest", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default="outputs/evaluation.csv")
parser.add_argument("--threshold", type=float, default=0.5)
args = parser.parse_args()

results = run_evaluation(args.manifest, args.checkpoint, threshold=args.threshold)
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
results.to_csv(args.output, index=False)
print(results.groupby(["dataset", "size_group"])[
    ["dice", "iou", "brier", "pixel_ece", "mean_pixel_entropy_bits"]
].mean())
