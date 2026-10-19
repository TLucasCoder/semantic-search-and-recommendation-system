from collections import defaultdict, Counter
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import json

from src.data.loader import data_loader, PROJECT_ROOT, Default_metadata, Default_items, Default_users

def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--input_items', type=str, default=Default_items,  
                        required=True, help='Path to the input items file')
    args = parser.parse_args()
    input_items_path = Path(args.input_items)
    
    if not input_items_path.exists():
        print(f"Error: The specified input items file does not exist: {input_items_path}")
        return
    
    data = data_loader(input_items_path)
    print(f"Loaded {len(data)} items from {input_items_path}")

if __name__ == "__main__":
    main()