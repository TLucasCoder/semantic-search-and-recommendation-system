from collections import defaultdict, Counter
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import json

'''
    Inputs:
    - CF interactions.jsonl: user/item indices, ratings, timestamps
    - CF users.jsonl and items.jsonl: ID mappings
    - Catalogue metadata: titles, descriptions, other product fields

    Outputs:
    - Sparse user-item matrix
    - User and item ID mappings
    - Item metadata aligned with the matrix's item columns
'''

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Default_metadata = PROJECT_ROOT / "data/processed/meta/interaction-focused/2000_electronic/2000_elec.jsonl"
Default_items = PROJECT_ROOT / "data/processed/review/interaction-focused/2000_electronic/cf/items.jsonl"
Default_users = PROJECT_ROOT / "data/processed/review/interaction-focused/2000_electronic/cf/users.jsonl"


def load_catalogue(source: Path = Default_metadata) -> tuple[list[str], list[str], list[dict]]:
    """Load TF-IDF inputs: IDs, text documents, and metadata in the same row order.

    documents[i] describes item_ids[i], and metadata[i] is its original record.
    These positions are local to this catalogue, not CF's item_index values.
    """
    item_ids, documents, metadata = [], [], []
    seen = set()
    with Path(source).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Expected a product object on line {line_number}.")
            product_id = item.get("parent_asin")
            if not isinstance(product_id, str) or not product_id.strip():
                raise ValueError(f"Missing product ID on line {line_number}.")
            if product_id in seen:
                raise ValueError(f"Duplicate product ID on line {line_number}: {product_id}")

            # Start with light cleaning; preserve model numbers and units.
            parts = []
            for field in ("title", "features", "description", "categories"):
                value = item.get(field)
                if isinstance(value, str):
                    parts.append(value)
                elif isinstance(value, list):
                    parts.extend(text for text in value if isinstance(text, str))
            document = " ".join(" ".join(parts).split())

            seen.add(product_id)
            item_ids.append(product_id)
            documents.append(document)
            metadata.append(item)
    return item_ids, documents, metadata


# load data from a file and return a list of lines
def data_loader(source: Path) -> np.ndarray:
    data = []
    with open(source, 'r') as f:
        for line in f:
            product = json.loads(line).get("parent_asin")
            if isinstance(product, str) and product.strip():
                data.append(product.strip())

    return np.array(data)



