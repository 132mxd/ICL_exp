#!/usr/bin/env python3
"""用验证集 LLM reward 运行 CASE，并保存可由统一评测入口复用的选择产物。"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Sequence

from ..ceil_training.common import load_ceil_training_data
from ..evaluation.config import (
    BOOLQ_LABELS, CMSQA_LABELS, MODEL_CONFIGS, PAWS_LABELS, PROJECT_ROOT,
    SST5_LABELS, DATASET_NAMES,
)
from ..evaluation.data_utils import read_json
from ..evaluation.metrics import exact_match, parse_prediction
from ..evaluation.model_client import query_vllm, resolve_served_model_id, server_model_ids
from ..evaluation.prompts import build_icl_prompt
from ..example_selectors import CASESelector, TransformerMeanEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CASE global demonstration selection")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--num-shots", type=int, choices=(1, 2, 4, 8, 16), required=True)
    parser.add_argument("--selector-model", choices=tuple(MODEL_CONFIGS), required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--max-pool-size", type=int, default=8000)
    parser.add_argument("--validation-size", type=int, default=20)
    parser.add_argument("--candidate-set-count", type=int, default=100)
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.11)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder", default="bert-base-uncased")
    parser.add_argument("--encoder-revision", default=None)
    parser.add_argument("--encoder-device", default="auto")
    parser.add_argument("--encoder-batch-size", type=int, default=64)
    parser.add_argument("--encoder-max-length", type=int, default=128)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "hf_cache")
    parser.add_argument("--embedding-cache-dir", type=Path, default=PROJECT_ROOT / "data" / "case_cache" / "embeddings")
    parser.add_argument("--banking77-dir", type=Path, default=PROJECT_ROOT / "data" / "banking77")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    positive = (
        args.max_pool_size, args.validation_size, args.candidate_set_count,
        args.top_m, args.max_rounds, args.encoder_batch_size, args.encoder_max_length,
        args.timeout,
    )
    if min(positive) <= 0:
        parser.error("size, count, length and timeout arguments must be positive")
    if args.top_m > args.candidate_set_count:
        parser.error("--top-m cannot exceed --candidate-set-count")
    if args.retries < 0:
        parser.error("--retries cannot be negative")
    return args


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    model_config = MODEL_CONFIGS[args.selector_model]
    base_url = (args.base_url or model_config["base_url"]).rstrip("/")
    configured_model_id = args.model_id or model_config["model_id"]
    served = server_model_ids(base_url, args.timeout)
    model_id = resolve_served_model_id(configured_model_id, served)

    # 与 CEIL 正式流水线共用数据构造函数：validation 永不取自 test，候选池经过
    # 去重、query overlap 清理，并统一限制为最多 8000 条。
    validation_queries, candidates = load_ceil_training_data(
        dataset=args.dataset,
        cache_dir=args.cache_dir,
        banking77_dir=args.banking77_dir,
        max_queries=args.validation_size,
        max_pool_size=args.max_pool_size,
        seed=args.seed,
    )
    if len(candidates) < args.num_shots:
        raise ValueError(
            f"CASE pool only has {len(candidates)} rows, fewer than {args.num_shots} shots"
        )
    print(
        f"CASE {args.dataset} {args.num_shots}-shot: validation={len(validation_queries)}, "
        f"pool={len(candidates)}, arms={args.candidate_set_count}, model={model_id}"
    )

    encoder = TransformerMeanEncoder(
        model_name=args.encoder,
        revision=args.encoder_revision,
        device=args.encoder_device,
        batch_size=args.encoder_batch_size,
        max_length=args.encoder_max_length,
        model_cache_dir=args.cache_dir / "models",
    )
    selector = CASESelector(
        candidates=candidates,
        validation_queries=validation_queries,
        encoder=encoder,
        dataset_name=args.dataset,
        seed=args.seed,
        candidate_set_count=args.candidate_set_count,
        top_m=args.top_m,
        epsilon=args.epsilon,
        delta=args.delta,
        max_rounds=args.max_rounds,
        embedding_cache_dir=args.embedding_cache_dir,
    )

    labels_by_dataset = {
        "sst5": SST5_LABELS,
        "paws": PAWS_LABELS,
        "boolq": BOOLQ_LABELS,
        "cmsqa": CMSQA_LABELS,
    }
    if args.dataset == "banking77":
        task_labels = tuple(
            item["label"]
            for item in sorted(
                read_json(args.banking77_dir / "labels.json"),
                key=lambda item: item["label_id"],
            )
        )
    else:
        task_labels = labels_by_dataset[args.dataset]

    reward_path = args.output.with_suffix(".rewards.json")
    pool_digest = hashlib.sha256()
    for item in candidates:
        pool_digest.update(str(item.get("id", "")).encode("utf-8"))
        pool_digest.update(b"\0")
    validation_digest = hashlib.sha256()
    for item in validation_queries:
        validation_digest.update(str(item.get("id", "")).encode("utf-8"))
        validation_digest.update(b"\0")
    expected = {
        "dataset": args.dataset, "num_shots": args.num_shots,
        "seed": args.seed, "model_id": model_id,
        "pool_size": len(candidates), "validation_size": len(validation_queries),
        "candidate_set_count": args.candidate_set_count,
        "encoder": args.encoder, "encoder_revision": args.encoder_revision,
        "pool_ids_sha256": pool_digest.hexdigest(),
        "validation_ids_sha256": validation_digest.hexdigest(),
    }
    rewards: Dict[str, float] = {}
    if reward_path.is_file():
        cached = json.loads(reward_path.read_text(encoding="utf-8"))
        if cached.get("config") == expected:
            rewards = {str(key): float(value) for key, value in cached.get("rewards", {}).items()}
            print(f"恢复 reward 缓存：{len(rewards)} 个 arms")

    def score(demonstrations: Sequence[Dict[str, Any]], arm: int) -> float:
        key = str(arm)
        if key in rewards:
            return rewards[key]
        correct = 0
        for index, query in enumerate(validation_queries, start=1):
            prompt = build_icl_prompt(args.dataset, query["prompt"], demonstrations)
            output = query_vllm(
                prompt=prompt,
                labels=task_labels,
                base_url=base_url,
                model_id=model_id,
                timeout=args.timeout,
                retries=args.retries,
                structured_output=True,
                max_tokens=32,
            )
            prediction = parse_prediction(output, task_labels)
            correct += int(exact_match(prediction, query["gold"]))
            print(f"arm={arm} validation={index}/{len(validation_queries)} correct={correct}")
        rewards[key] = correct / len(validation_queries)
        atomic_write_json(reward_path, {"config": expected, "rewards": rewards})
        return rewards[key]

    demonstrations, metadata = selector.select(args.num_shots, score)
    metadata.update({
        "selector_model": args.selector_model,
        "selector_model_id": model_id,
        "encoder": args.encoder,
        "encoder_revision": args.encoder_revision,
        "max_pool_size": args.max_pool_size,
    })
    atomic_write_json(args.output, {"metadata": metadata, "demonstrations": demonstrations})
    print(f"CASE 选择完成：{args.output}")
    print(f"selected_ids={[item.get('id') for item in demonstrations]}")


if __name__ == "__main__":
    main()
