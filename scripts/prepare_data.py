import argparse
import json
from event_forecasting.data.epl import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download once and audit EPL data")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--download", action="store_true", help="Download missing seasons only")
    args = parser.parse_args()
    print(json.dumps(prepare(args.config,args.download),indent=2))
