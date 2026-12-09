import argparse
from datasets import load_dataset
from summarizer.config import load_config
from summarizer.observability import observed
import logfire


@observed("dataset ingestion")
def main():
    parser = argparse.ArgumentParser(description="Download the configured dataset")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dataset = load_dataset(cfg["dataset"], cfg["config"], revision=cfg["revision"])
    dataset.save_to_disk(cfg["raw_dir"])
    logfire.info("Dataset downloaded", split_sizes={name: len(split) for name, split in dataset.items()})
    print(f"Raw dataset saved to {cfg['raw_dir']}")


if __name__ == "__main__":
    main()
