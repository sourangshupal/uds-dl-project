"""Extract a SageMaker model archive while rejecting unsafe archive members."""
import sys
import tarfile
from pathlib import Path

archive, destination = map(Path, sys.argv[1:])
destination.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive, "r:gz") as tar:
    tar.extractall(destination, filter="data")
