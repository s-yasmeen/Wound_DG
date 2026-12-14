import argparse
from wounddg.adapters import build_fuseg_manifests

parser = argparse.ArgumentParser(description="Prepare official FUSeg manifests")
parser.add_argument("--root", required=True, help="FUSeg challenge dataset root")
parser.add_argument("--output-dir", default="data/manifests")
args = parser.parse_args()

manifests = build_fuseg_manifests(args.root, args.output_dir)
for split, frame in manifests.items():
    print(f"{split}: {len(frame)} pairs")
print("The official challenge split is preserved. Patient-level independence must be verified separately.")
