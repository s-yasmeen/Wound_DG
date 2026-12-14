import argparse
from wounddg.engine import run_training

parser = argparse.ArgumentParser(description="Train a WoundDG segmentation baseline")
parser.add_argument("--train-manifest", required=True)
parser.add_argument("--val-manifest", required=True)
parser.add_argument("--output-dir", default="outputs")
parser.add_argument("--model", choices=["unet", "deeplabv3"], default="unet")
parser.add_argument("--image-size", type=int, default=512)
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--learning-rate", type=float, default=1e-4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num-workers", type=int, default=0)
args = parser.parse_args()

run_training(args.train_manifest, args.val_manifest, args.output_dir, args.model,
             args.image_size, args.batch_size, args.epochs, args.learning_rate,
             args.seed, args.num_workers)
