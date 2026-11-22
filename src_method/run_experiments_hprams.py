from glob import glob
import sys

from tqdm import tqdm
from main import main
config_paths = sys.argv[1] if len(sys.argv) > 1 else "configs/*.json"
for config_path in tqdm(glob(config_paths), desc="Running experiments"):
    print(f"Running experiment with config: {config_path}")
    main(config_path)