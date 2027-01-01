from __future__ import annotations

import json
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
EXTRACTED_DIR = BASE_DIR / "extracted_data"
FINAL_DIR = BASE_DIR / "final_dictionary"

# Written by modify_dictionary.py, so that nothing is added here a second time:
MOVED_KEY = "signs_moved_to"      # in a category: the files its signs were moved to
EARLIER_KEY = "earlier_words"     # in a sign: its main words before they were corrected


def normalize_word(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


def load_dictionary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not isinstance(data.get("signs"), list):
        raise ValueError("Expected a JSON object containing a 'signs' list.")
    return data


def save_json_safely(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
        file.write("\n")
    temporary_path.replace(path)


def word_pair(sign: dict) -> tuple[str, str]:
    """A sign is identified by its English + Nepali pair. The same English word with
    a different Nepali word (e.g. two "Day" signs) is a different sign."""
    return normalize_word(sign.get("primary_english", "")), normalize_word(sign.get("primary_nepali", ""))


def known_pairs(path: Path, data: dict, checked: set | None = None) -> set[tuple[str, str]]:
    """The word pairs of every sign that is or was in this category: also the ones that
    were moved to another category, and the words of a sign before they were corrected."""
    checked = checked if checked is not None else set()
    checked.add(path.name)
    pairs = set()
    for sign in data["signs"]:
        pairs.add(word_pair(sign))
        pairs.update(word_pair(earlier) for earlier in sign.get(EARLIER_KEY) or [])
    for name in data.get(MOVED_KEY) or []:
        if name in checked:
            continue
        moved_path = path.parent / name
        if not moved_path.exists():
            raise ValueError(f"signs were moved from {path.name} to {name}, but that file is missing, "
                             "so they would be added again.")
        pairs |= known_pairs(moved_path, load_dictionary(moved_path), checked)
    return pairs


def merge_one_file(source_path: Path, destination_path: Path):
    source_data = load_dictionary(source_path)

    if not destination_path.exists():
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
        return {"copied": True, "added": len(source_data["signs"]), "skipped": 0}

    destination_data = load_dictionary(destination_path)
    destination_signs = destination_data["signs"]

    existing_pairs = known_pairs(destination_path, destination_data)
    try:
        next_number = max((int(s.get("sign_number", 0)) for s in destination_signs), default=0) + 1
    except (TypeError, ValueError):
        next_number = len(destination_signs) + 1

    added = 0
    skipped = 0
    for source_sign in source_data["signs"]:
        english, nepali = word_pair(source_sign)
        if not english or not nepali:
            print(f"  WARNING: incomplete sign skipped in {source_path.name}.")
            skipped += 1
            continue

        # Duplicate only when BOTH the English and the Nepali words match.
        if (english, nepali) in existing_pairs:
            skipped += 1
            continue

        new_sign = dict(source_sign)
        new_sign["sign_number"] = next_number
        next_number += 1
        if new_sign.get("secondary_words") in (None, []):
            new_sign["secondary_words"] = {"english": [], "nepali": [], "roman": []}
        destination_signs.append(new_sign)
        existing_pairs.add((english, nepali))
        added += 1

    # Do not change existing entries or their manually maintained secondary words.
    if added:
        if not destination_data.get("category"):
            destination_data["category"] = source_data.get("category", source_path.stem)
        if not destination_data.get("category_nepali"):
            destination_data["category_nepali"] = source_data.get("category_nepali", "")
        save_json_safely(destination_path, destination_data)

    return {"copied": False, "added": added, "skipped": skipped}


def main():
    if not EXTRACTED_DIR.exists():
        print(f"Folder not found: {EXTRACTED_DIR}")
        print("Run extractor.py first.")
        return

    source_files = sorted(EXTRACTED_DIR.glob("*.json"), key=lambda p: p.name.casefold())
    if not source_files:
        print("No JSON files found in extracted_data.")
        return

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    total_added = total_skipped = total_copied = 0
    print("Starting dictionary merge...\n")

    for source_path in source_files:
        try:
            result = merge_one_file(source_path, FINAL_DIR / source_path.name)
            total_added += result["added"]
            total_skipped += result["skipped"]
            if result["copied"]:
                total_copied += 1
                print(f"{source_path.name}: copied new category ({result['added']} signs).")
            else:
                print(f"{source_path.name}: {result['added']} new sign(s) added; {result['skipped']} skipped.")
        except Exception as exc:
            print(f"ERROR processing {source_path.name}: {exc}")

    print("\nMerge finished.")
    print(f"New category files copied: {total_copied}")
    print(f"New signs added: {total_added}")
    print(f"Signs skipped: {total_skipped}")
    print(f"Final dictionary: {FINAL_DIR}")


if __name__ == "__main__":
    main()
