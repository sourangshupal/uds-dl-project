import argparse
from datasets import DatasetDict, load_from_disk
from summarizer.config import load_config
from summarizer.data.validate import valid_record
from summarizer.observability import observed
import logfire


def prepare(cfg: dict) -> DatasetDict:
    raw = load_from_disk(cfg["raw_dir"])
    splits = {}
    for name in ("train", "validation", "test"):
        limit = cfg["limits"][name]
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError(f"Limit for {name} must be a positive integer")
        valid = raw[name].filter(valid_record)
        splits[name] = valid.shuffle(seed=cfg["seed"]).select(range(min(limit, len(valid))))
        if not len(splits[name]):
            raise ValueError(f"No valid examples in {name}")
        print(f"{name}: selected {len(splits[name])} of {len(valid)} valid examples")
        logfire.info("Dataset split prepared", split=name, selected=len(splits[name]), valid=len(valid), total=len(raw[name]))
    result = DatasetDict(splits)
    result.save_to_disk(cfg["prepared_dir"])
    return result


@observed("dataset preparation")
def main():
    parser = argparse.ArgumentParser(description="Validate and select dataset splits")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    prepare(cfg)
    print(f"Prepared dataset saved to {cfg['prepared_dir']}")


if __name__ == "__main__":
    main()
