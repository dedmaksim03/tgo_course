"""Лабораторная 4. Задание: assignments/04/README.md в репозитории курса.

Запуск: python lab04/run.py, для CI python lab04/run.py --fast.
Адаптер обучается в lab04/train.ipynb и лежит в lab04/artifacts/adapter/.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import psutil
import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import DATASET_NAME, count_classes, prepare_data
from inference import predict
from prompts import MODEL_NAME, build_messages, format_prompt

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
MODES = ("zero_shot", "few_shot", "adapter")


def calculate_metrics(labels, predictions):
    # 0 не входит в шкалу: invalid считается ошибкой, а не исключается из F1.
    scored_predictions = [value if value is not None else 0 for value in predictions]
    per_class = f1_score(labels, scored_predictions, labels=[1, 2, 3, 4, 5], average=None, zero_division=0)
    errors = [abs(label - pred) for label, pred in zip(labels, predictions) if pred is not None]
    invalid = predictions.count(None)
    return {
        "accuracy": float(accuracy_score(labels, scored_predictions)),
        "f1_macro": float(per_class.mean()),
        "f1_per_class": {str(star): float(value) for star, value in enumerate(per_class, 1)},
        "mae_stars": sum(errors) / len(errors) if errors else None,
        "invalid": invalid,
        "invalid_rate": invalid / len(labels),
    }


def evaluate_mode(model, tokenizer, test_data, examples, mode, rows):
    device = model.device
    process = psutil.Process()
    peak_memory = process.memory_info().rss
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    predictions = []
    prompt_tokens = 0
    start = perf_counter()
    for index, example in enumerate(test_data):
        prompt = format_prompt(tokenizer, build_messages(example["text"], examples))
        prompt_tokens += len(tokenizer.encode(prompt, add_special_tokens=False))
        raw_answer, prediction = predict(model, tokenizer, prompt)
        predictions.append(prediction)
        rows[index][mode] = prediction
        rows[index][f"raw_{mode}"] = raw_answer
        if device.type == "cpu":
            peak_memory = max(peak_memory, process.memory_info().rss)
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(test_data):
            print(f"{mode}: {index + 1}/{len(test_data)}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory = torch.cuda.max_memory_allocated(device)
    elapsed = perf_counter() - start
    metrics = calculate_metrics(list(test_data["stars"]), predictions)
    metrics.update({
        "sec_per_example": elapsed / len(test_data),
        "prompt_tokens": prompt_tokens / len(test_data),
        "peak_memory_gb": peak_memory / 1024 ** 3,
    })
    print(
        f"{mode}: accuracy={metrics['accuracy']:.3f}, macro-F1={metrics['f1_macro']:.3f}, "
        f"invalid={metrics['invalid']}, {metrics['sec_per_example']:.3f} с/пример",
        flush=True,
    )
    return metrics


def save_results(metrics, rows):
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    columns = ["idx", "label", *MODES, *(f"raw_{mode}" for mode in MODES)]
    with (ARTIFACTS / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()

    _, few_shot_data, test_data = prepare_data(
        load_dataset(DATASET_NAME), fast=args.fast,
    )
    ARTIFACTS.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}; CUDA используется: {device == 'cuda'}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype="auto").to(device)
    model.eval()
    model.config.use_cache = True
    adapter_path = ARTIFACTS / "adapter"
    metrics = {
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "n_test": len(test_data),
        "fast": args.fast,
        "device": device,
        "class_counts": count_classes(test_data),
        "adapter_missing": not adapter_path.is_dir(),
        "few_shot_examples": [{"text": item["text"], "label": item["stars"]} for item in few_shot_data],
        "modes": {},
    }
    rows = [
        {"idx": index, "label": item["stars"], **{mode: None for mode in MODES},
         **{f"raw_{mode}": "" for mode in MODES}}
        for index, item in enumerate(test_data)
    ]
    for mode, examples in (("zero_shot", ()), ("few_shot", few_shot_data)):
        metrics["modes"][mode] = evaluate_mode(model, tokenizer, test_data, examples, mode, rows)
        save_results(metrics, rows)
    if not metrics["adapter_missing"]:
        # Подключаем адаптер после оценки базовой модели, чтобы не смешать режимы.
        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        metrics["modes"]["adapter"] = evaluate_mode(model, tokenizer, test_data, (), "adapter", rows)
        save_results(metrics, rows)
    else:
        print("Адаптер не найден: оценены только zero-shot и few-shot.", flush=True)
    print(f"Результаты сохранены в {ARTIFACTS}", flush=True)


if __name__ == "__main__":
    main()
