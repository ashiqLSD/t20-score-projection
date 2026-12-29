"""One-command runner for the T20 Score Projection ML project.

Usage:
    python run_all.py            # generate data (if needed), train, and start web app
    python run_all.py --retrain  # regenerate dataset, retrain models, and start web app
    python run_all.py --build    # regenerate dataset and retrain without starting server
"""

from __future__ import annotations

import argparse
import sys

import config
from data.generate_dataset import generate_dataset
from ml.train import train_and_export


def main() -> int:
    parser = argparse.ArgumentParser(description="T20 Score Projection ML Pipeline & Web App")
    parser.add_argument("--retrain", action="store_true", help="Force dataset regeneration and retraining")
    parser.add_argument("--build", action="store_true", help="Generate dataset and train models, then exit")
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT, help="HTTP server port")
    args = parser.parse_args()

    if args.retrain or args.build or not config.SNAPSHOTS_CSV.exists():
        print("Step 1/2: Generating T20 cricket dataset...")
        matches, snapshots = generate_dataset()
        print(f"  -> {len(matches)} matches, {len(snapshots)} snapshots saved.")

    if args.retrain or args.build or not config.MODEL_ARTIFACT_PATH.exists():
        print("Step 2/2: Training Ridge, Random Forest & Gradient Boosting models...")
        train_and_export()

    if args.build:
        return 0

    from backend.app import create_server

    server = create_server(host=config.DEFAULT_HOST, port=args.port)
    print(f"\nServing T20 Score Projection Web App at http://{config.DEFAULT_HOST}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
