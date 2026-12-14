import argparse
from wounddg.adapters import build_woundsdb_manifest

parser = argparse.ArgumentParser(description="Prepare WoundsDB photo/mask manifest")
parser.add_argument("--root", required=True, help="WoundsDB unprocessed patients directory")
parser.add_argument("--output", default="data/manifests/woundsdb_all.csv")
args = parser.parse_args()

manifest = build_woundsdb_manifest(args.root, args.output)
print(f"Wrote {len(manifest)} photo/mask pairs to {args.output}")
print("Use patient_id and episode_id for grouped splits; keep all visits from a patient together.")
