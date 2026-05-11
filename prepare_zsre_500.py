import argparse
from typing import Any, Dict, List, Optional

from utils import load_json, save_json


LOCALITY_POOL = [
    {
        "prompt": "The capital of France is",
        "ground_truth": "Paris",
    },
    {
        "prompt": "The capital of Germany is",
        "ground_truth": "Berlin",
    },
    {
        "prompt": "The capital of Italy is",
        "ground_truth": "Rome",
    },
    {
        "prompt": "The largest planet in the Solar System is",
        "ground_truth": "Jupiter",
    },
    {
        "prompt": "The author of Hamlet is",
        "ground_truth": "William Shakespeare",
    },
]


def text_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        if "str" in value:
            return text_value(value["str"])
        if "text" in value:
            return text_value(value["text"])
    if isinstance(value, list) and value:
        return text_value(value[0])
    return str(value).strip()


def first_existing(record: Dict[str, Any], keys: List[str]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, "", []):
            return record[key]
    return None


def extract_prompt(record: Dict[str, Any]) -> Optional[str]:
    requested = record.get("requested_rewrite")
    if isinstance(requested, dict):
        prompt = text_value(first_existing(requested, ["prompt", "question"]))
        subject = text_value(first_existing(requested, ["subject"]))
        if prompt and "{}" in prompt and subject:
            return prompt.format(subject)
        return prompt
    return text_value(first_existing(record, ["prompt", "src", "question"]))


def extract_subject(record: Dict[str, Any], prompt: str) -> str:
    requested = record.get("requested_rewrite")
    if isinstance(requested, dict):
        subject = text_value(first_existing(requested, ["subject"]))
        if subject:
            return subject
    subject = text_value(first_existing(record, ["subject"]))
    if subject:
        return subject
    return prompt.split("?")[0].split()[-1].strip(" .,:;")


def extract_target_new(record: Dict[str, Any]) -> Optional[str]:
    requested = record.get("requested_rewrite")
    if isinstance(requested, dict):
        target_new = first_existing(requested, ["target_new", "target", "alt"])
        if target_new is not None:
            return text_value(target_new)
    return text_value(first_existing(record, ["target_new", "alt", "answer_new", "new_answer", "target"]))


def extract_ground_truth(record: Dict[str, Any]) -> Optional[str]:
    requested = record.get("requested_rewrite")
    if isinstance(requested, dict):
        ground_truth = first_existing(requested, ["ground_truth", "target_true", "answers"])
        if ground_truth is not None:
            return text_value(ground_truth)
    return text_value(first_existing(record, ["ground_truth", "answers", "answer", "target_true"]))


def extract_rephrase(record: Dict[str, Any], prompt: str) -> str:
    rephrase = first_existing(
        record,
        ["rephrase_prompt", "rephrase", "paraphrase_prompts", "paraphrases"],
    )
    value = text_value(rephrase)
    return value or prompt


def convert_record(record: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    prompt = extract_prompt(record)
    target_new = extract_target_new(record)
    ground_truth = extract_ground_truth(record)
    if not prompt or not target_new or not ground_truth:
        return None

    locality = LOCALITY_POOL[index % len(LOCALITY_POOL)]
    return {
        "case_id": f"zsre_{index:04d}",
        "subject": extract_subject(record, prompt),
        "prompt": prompt,
        "target_new": target_new,
        "ground_truth": ground_truth,
        "rephrase_prompt": extract_rephrase(record, prompt),
        "locality_prompt": locality["prompt"],
        "locality_ground_truth": locality["ground_truth"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ZsRE MEND data to the assignment format.")
    parser.add_argument("--input", default="data/raw/zsre_mend_eval.json")
    parser.add_argument("--out", default="data/zsre_500.json")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    raw = load_json(args.input)
    if isinstance(raw, dict):
        for key in ["data", "records", "examples"]:
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break

    converted = []
    skipped = 0
    for record in raw:
        item = convert_record(record, len(converted))
        if item is None:
            skipped += 1
            continue
        converted.append(item)
        if len(converted) >= args.limit:
            break

    if len(converted) < args.limit:
        raise ValueError(f"Only converted {len(converted)} records; skipped {skipped}.")

    save_json(converted, args.out)
    print(f"Saved {len(converted)} records to {args.out}; skipped {skipped}.")
    print("First converted record:")
    print(converted[0])


if __name__ == "__main__":
    main()
