"""Extract item text aligned with the collaborative-filtering item mapping."""

from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path


@dataclass(frozen=True)
class ItemText:
    parent_asin: str
    item_index: int
    text: str


@dataclass(frozen=True)
class ItemMetadata:
    parent_asin: str
    item_index: int
    metadata: dict


class _PlainTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def clean_item_text(text: str) -> str:
    """Remove HTML and extra whitespace, preserving technical notation."""
    parser = _PlainTextParser()
    parser.feed(text)
    parser.close()
    plain_text = "".join(parser.parts)
    return " ".join(plain_text.split())


def extract_item_text(item: dict) -> str:
    """Combine the title and feature bullets; retain empty text as empty."""
    title = item.get("title")
    features = item.get("features")
    parts = []

    if title is not None:
        if not isinstance(title, str):
            raise ValueError("Item title must be a string or null.")
        title = clean_item_text(title)
        if title:
            parts.append(title)

    if features is None:
        features = []
    elif isinstance(features, str):
        features = [features]
    elif not isinstance(features, list):
        raise ValueError("Item features must be a string, a list of strings, or null.")

    for feature in features:
        if not isinstance(feature, str):
            raise ValueError("Each item feature must be a string.")
        feature = clean_item_text(feature)
        if feature:
            parts.append(feature)

    return "\n".join(parts)


def read_jsonl(path: str | Path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}.") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object in {path}, line {line_number}.")
            yield row


def _item_id(row: dict) -> str:
    product_id = row.get("parent_asin")
    if not isinstance(product_id, str) or not product_id.strip():
        raise ValueError("Each item needs a nonempty parent_asin.")
    return product_id


def load_item_metadata(catalogue_path: str | Path, items_path: str | Path) -> list[ItemMetadata]:
    """Join catalogue metadata to the item mapping in index order."""
    catalogue_by_id = {}
    for item in read_jsonl(catalogue_path):
        product_id = _item_id(item)
        if product_id in catalogue_by_id:
            raise ValueError(f"Duplicate catalogue parent_asin: {product_id}.")
        catalogue_by_id[product_id] = item

    records_by_index = {}
    mapped_ids = set()
    for item in read_jsonl(items_path):
        product_id = _item_id(item)
        item_index = item.get("item_index")
        if type(item_index) is not int or item_index < 0:
            raise ValueError(f"Invalid item_index for {product_id}.")
        if product_id in mapped_ids or item_index in records_by_index:
            raise ValueError(f"Duplicate item mapping for {product_id} or index {item_index}.")
        if product_id not in catalogue_by_id:
            raise ValueError(f"Missing catalogue metadata for {product_id}.")

        records_by_index[item_index] = ItemMetadata(product_id, item_index, catalogue_by_id[product_id])
        mapped_ids.add(product_id)

    if not records_by_index:
        raise ValueError("Item mapping is empty.")
    if sorted(records_by_index) != list(range(len(records_by_index))):
        raise ValueError("Item indices must be contiguous and start at zero.")

    records = []
    for item_index in range(len(records_by_index)):
        records.append(records_by_index[item_index])
    return records


def item_text_records(items: list[ItemMetadata]) -> list[ItemText]:
    """Extract text without changing item order or identity."""
    records = []
    for item in items:
        try:
            text = extract_item_text(item.metadata)
        except ValueError as error:
            raise ValueError(f"Invalid text for {item.parent_asin}: {error}") from error
        records.append(ItemText(item.parent_asin, item.item_index, text))
    return records


def load_item_text(catalogue_path: str | Path, items_path: str | Path) -> list[ItemText]:
    """Return one text record per mapped item, ordered by item_index."""
    items = load_item_metadata(catalogue_path, items_path)
    return item_text_records(items)
