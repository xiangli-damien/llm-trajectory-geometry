#!/usr/bin/env python3
import argparse
import json
import os
import re
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import jsonlines
from datasets import load_dataset, get_dataset_config_names
from huggingface_hub import snapshot_download, hf_hub_download


MODEL_MAP = {
    "Llama-3-8B-Instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
    "Mistral-7B-Instruct-v0.2": "mistralai/Mistral-7B-Instruct-v0.2",
    "Qwen2-7B-Instruct": "Qwen/Qwen2-7B-Instruct",
}

BELEBELE_DEFAULT_LANGS = [
    "eng_Latn", "zho_Hans", "deu_Latn", "fra_Latn", 
    "spa_Latn", "jpn_Jpan", "rus_Cyrl", "arb_Arab"
]

MGSM_LANGS = ["en", "es", "fr", "de", "ru", "zh", "ja", "th", "sw", "bn", "te"]


def download_model(
    model_name: Optional[str] = None,
    model_id: Optional[str] = None,
    model_dir: str = "storage/models",
    revision: Optional[str] = None,
    token: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
) -> None:
    if model_name:
        model_id = MODEL_MAP.get(model_name)
        if not model_id:
            raise ValueError(f"Unknown model name: {model_name}. Available: {list(MODEL_MAP.keys())}")
        local_dir = Path(model_dir) / model_name
    elif model_id:
        local_dir = Path(model_dir) / model_id.split("/")[-1]
    else:
        raise ValueError("Either model_name or model_id must be specified")

    local_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"[download] Downloading model: {model_id}")
    print(f"[download] Local directory: {local_dir}")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        revision=revision,
        token=token,
        local_dir_use_symlinks=False,
        ignore_patterns=ignore_patterns or [],
    )

    print(f"[download] Model downloaded successfully!")


def download_gsm8k(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading GSM8K...")
    dataset = load_dataset("gsm8k", "main", split="test")

    data = []
    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break
        
        answer = item["answer"].split("####")[-1].strip()
        clean_solution = item["answer"].split("####")[0].strip()

        data.append({
            "id": idx,
            "dataset": "gsm8k",
            "question": item["question"],
            "answer": answer,
            "type": "math_word_problem",
            "full_solution": clean_solution,
        })

    return data


def _load_mgsm_tsv(lang: str, split: str = "test") -> List[Dict[str, str]]:
    filename = f"mgsm_{lang}.tsv"
    try:
        path = hf_hub_download(
            repo_id="juletxara/mgsm",
            repo_type="dataset",
            filename=filename,
        )
    except Exception as e:
        raise FileNotFoundError(f"Could not find MGSM file for language {lang}: {e}")
    
    items = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            q = row[0].strip()
            a = row[1].strip()
            items.append({"question": q, "answer": a})
    return items


def download_mgsm(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading MGSM (multilingual)...")
    
    lang_data = {}
    for lang in MGSM_LANGS:
        try:
            items = _load_mgsm_tsv(lang)
            lang_data[lang] = items
            print(f"    Loaded {len(items)} items for language: {lang}")
        except Exception as e:
            print(f"    Failed to load language {lang}: {e}")
            continue
    
    if not lang_data:
        print("    Warning: No languages loaded for MGSM")
        return []
    
    max_items = max(len(items) for items in lang_data.values())
    data = []
    
    for idx in range(max_items):
        if max_samples and idx >= max_samples:
            break
        
        item = {
            "id": idx,
            "dataset": "mgsm",
            "type": "math_word_problem",
        }
        
        answer = None
        for lang, items in lang_data.items():
            if idx < len(items):
                item[lang] = items[idx]["question"]
                if answer is None:
                    answer = items[idx]["answer"]
        
        item["answer"] = str(answer) if answer is not None else ""
        data.append(item)
    
    return data


def download_mmlu(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading MMLU...")
    dataset = load_dataset("cais/mmlu", "all", split="test")

    data = []
    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break

        question = item["question"]
        choices = item["choices"]
        options = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
        full_question = f"{question}\n\nChoices:\n{options}"

        data.append({
            "id": idx,
            "dataset": "mmlu",
            "question": full_question,
            "answer": chr(65 + item["answer"]),
            "type": "multiple_choice",
            "subject": item.get("subject", "unknown"),
            "num_choices": len(choices),
        })

    return data


def download_commonsenseqa(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading CommonsenseQA...")
    dataset = load_dataset("commonsense_qa", split="validation")

    data = []
    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break

        choices = item["choices"]
        question_text = item["question"]
        options = "\n".join([
            f"{label}. {text}"
            for label, text in zip(choices["label"], choices["text"])
        ])
        full_question = f"{question_text}\n\nChoices:\n{options}"

        data.append({
            "id": idx,
            "dataset": "commonsenseqa",
            "question": full_question,
            "answer": item["answerKey"],
            "type": "multiple_choice",
            "num_choices": len(choices["label"]),
        })

    return data


def download_hotpotqa(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading HotpotQA...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation")

    data = []
    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break

        question = item["question"]
        context = item.get("context", {})

        context_parts = []
        if context and "title" in context and "sentences" in context:
            titles = context["title"]
            sentences_list = context["sentences"]
            for i, (title, sentences) in enumerate(zip(titles, sentences_list)):
                if i < 5:
                    context_text = f"{title}: " + " ".join(sentences)
                    context_parts.append(context_text)

        if context_parts:
            context_text = "\n\n".join(context_parts)
            full_question = f"{question}\n\nContext:\n{context_text}"
        else:
            full_question = question

        data.append({
            "id": idx,
            "dataset": "hotpotqa",
            "question": full_question,
            "answer": item["answer"],
            "type": "multi_hop_reasoning",
            "level": item.get("level", "medium"),
        })

    return data


def download_theoremqa(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading TheoremQA...")
    dataset = load_dataset("TIGER-Lab/TheoremQA", split="test")

    data = []
    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break

        entry = {
            "id": idx,
            "dataset": "theoremqa",
            "question": item["Question"],
            "answer": str(item["Answer"]),
            "answer_type": item.get("Answer_type", ""),
            "type": "theorem_application",
        }

        if "Theorem" in item:
            entry["theorem"] = item["Theorem"]

        data.append(entry)

    return data


def download_belebele(output_dir: Path, max_samples: Optional[int] = None, all_langs: bool = False) -> List[Dict[str, Any]]:
    print("  Downloading Belebele...")
    
    if all_langs:
        configs = get_dataset_config_names("facebook/belebele")
        print(f"    Loading all {len(configs)} languages")
    else:
        configs = BELEBELE_DEFAULT_LANGS
        print(f"    Loading default languages: {configs}")
    
    data = []
    lang_count = {}
    
    for cfg in configs:
        try:
            dataset = load_dataset("facebook/belebele", cfg, split="test")
            
            for idx, item in enumerate(dataset):
                if max_samples:
                    current_lang_count = lang_count.get(cfg, 0)
                    if current_lang_count >= max_samples:
                        break
                    lang_count[cfg] = current_lang_count + 1
                
                question = item["question"]
                passage = item["flores_passage"]

                options = []
                for i in range(1, 5):
                    option_key = f"mc_answer{i}"
                    if option_key in item:
                        options.append(f"({chr(64+i)}) {item[option_key]}")

                full_question = f"Passage:\n{passage}\n\nQuestion: {question}\n\nChoices:\n" + "\n".join(options)

                answer_num = item.get("correct_answer_num", 0)
                if isinstance(answer_num, str):
                    answer_num = int(answer_num) if answer_num.isdigit() else 0
                answer = chr(64 + answer_num) if answer_num > 0 else ""

                data.append({
                    "id": f"{cfg}_{idx}",
                    "dataset": "belebele",
                    "language": cfg,
                    "question": full_question,
                    "answer": answer,
                    "type": "reading_comprehension",
                })
                
        except Exception as e:
            print(f"    Failed to load language {cfg}: {e}")
            continue
    
    return data


def download_math(output_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    print("  Downloading MATH...")
    
    sources = [
        ("EleutherAI/hendrycks_math", "all"),
        ("lighteval/MATH-Hard", None),
    ]

    for source, config in sources:
        try:
            print(f"    Trying source: {source}")
            
            if config == "all":
                configs = get_dataset_config_names(source)
                data = []
                for cfg in configs:
                    if max_samples and len(data) >= max_samples:
                        break
                    try:
                        ds = load_dataset(source, cfg, split="test")
                        for idx, item in enumerate(ds):
                            if max_samples and len(data) >= max_samples:
                                break
                            
                            answer = extract_math_answer(item.get("solution", ""))
                            data.append({
                                "id": f"{cfg}_{idx}",
                                "dataset": "math",
                                "question": item.get("problem", ""),
                                "answer": answer,
                                "type": cfg,
                                "level": item.get("level", ""),
                                "solution": item.get("solution", ""),
                            })
                    except Exception:
                        continue
                
                if data:
                    return data
            else:
                ds = load_dataset(source, split="test")
                data = []
                for idx, item in enumerate(ds):
                    if max_samples and idx >= max_samples:
                        break
                    
                    answer = extract_math_answer(item.get("solution", ""))
                    data.append({
                        "id": idx,
                        "dataset": "math",
                        "question": item.get("problem", ""),
                        "answer": answer,
                        "type": item.get("type", "unknown"),
                        "level": item.get("level", ""),
                        "solution": item.get("solution", ""),
                    })
                
                if data:
                    return data
                    
        except Exception as e:
            print(f"    Source failed: {e}")
            continue

    return []


def extract_math_answer(solution: str) -> str:
    if not solution:
        return ""

    boxed_pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
    matches = re.findall(boxed_pattern, solution, re.DOTALL)

    if matches:
        answer = matches[-1].strip()
        answer = answer.replace("$", "")
        return answer

    if "The answer is" in solution:
        answer = solution.split("The answer is")[-1]
        answer = answer.split(".")[0].split("\n")[0].strip()
        return answer

    return ""


def save_dataset(data: List[Dict[str, Any]], output_path: Path) -> None:
    with jsonlines.open(output_path, mode='w') as writer:
        for item in data:
            writer.write(item)
    print(f"  Saved {len(data)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Download models and datasets")
    
    parser.add_argument("--model-name", type=str, help="Model name (e.g., Qwen2-7B-Instruct)")
    parser.add_argument("--model-id", type=str, help="HuggingFace model ID to download")
    parser.add_argument("--model-dir", type=str, default="storage/models", help="Model directory")
    parser.add_argument("--revision", type=str, default=None, help="Model revision")
    parser.add_argument("--token", type=str, default=os.getenv("HF_TOKEN"), help="HF token")
    parser.add_argument("--ignore-pattern", action="append", default=[], help="Patterns to ignore")

    parser.add_argument("--download-datasets", action="store_true", help="Download datasets")
    parser.add_argument("--datasets", nargs="+", default=[
        "gsm8k", "mgsm", "mmlu", "commonsenseqa", "hotpotqa", "theoremqa", "belebele", "math"
    ], help="Datasets to download")
    parser.add_argument("--dataset-dir", type=str, default="storage/datasets", help="Dataset output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples per dataset")
    parser.add_argument("--belebele-all-langs", action="store_true", help="Download all Belebele languages")

    args = parser.parse_args()

    if args.model_name or args.model_id:
        download_model(
            model_name=args.model_name,
            model_id=args.model_id,
            model_dir=args.model_dir,
            revision=args.revision,
            token=args.token,
            ignore_patterns=args.ignore_pattern,
        )

    if args.download_datasets:
        output_dir = Path(args.dataset_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[download] Downloading datasets to {output_dir}")

        dataset_funcs = {
            "gsm8k": download_gsm8k,
            "mgsm": download_mgsm,
            "mmlu": download_mmlu,
            "commonsenseqa": download_commonsenseqa,
            "hotpotqa": download_hotpotqa,
            "theoremqa": download_theoremqa,
            "math": download_math,
        }

        for ds_name in args.datasets:
            if ds_name == "belebele":
                try:
                    data = download_belebele(output_dir, args.max_samples, args.belebele_all_langs)
                    if data:
                        save_dataset(data, output_dir / f"{ds_name}.jsonl")
                except Exception as e:
                    print(f"  Failed to download {ds_name}: {e}")
            elif ds_name in dataset_funcs:
                try:
                    data = dataset_funcs[ds_name](output_dir, args.max_samples)
                    if data:
                        save_dataset(data, output_dir / f"{ds_name}.jsonl")
                except Exception as e:
                    print(f"  Failed to download {ds_name}: {e}")

        print("\n[download] Dataset download complete!")


if __name__ == "__main__":
    main()