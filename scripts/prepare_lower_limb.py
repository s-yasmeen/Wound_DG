import argparse
from wounddg.adapters import build_lower_limb_manifest

parser = argparse.ArgumentParser(description="Prepare Lower Limb and Feet v3 manifest")
parser.add_argument("--root", required=True, help="Extracted dataset directory")
parser.add_argument("--output", default="data/manifests/lower_limb_all.csv")
parser.add_argument("--split", default="unspecified")
args = parser.parse_args()

manifest = build_lower_limb_manifest(args.root, args.output, args.split)
print(f"Wrote {len(manifest)} image-mask pairs to {args.output}")
print("Patient identifiers are not inferred; create a defensible split before training.")
