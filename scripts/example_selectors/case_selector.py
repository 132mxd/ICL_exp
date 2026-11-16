"""CASE：用线性 bandit 从全局候选示例集合中选择固定 ICL demonstrations。"""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .bm25_selector import input_to_text


class CASESelector:
    """复现 CASE 的“聚类构造 arms + gap-index 线性 top-m bandit”主流程。

    CASE 与 KATE/CEIL 不同：它不是为每条测试 query 单独检索，而是在验证集上
    找到一套全局 demonstrations，最终测试集中的每条样本都复用这套示例。
    """

    def __init__(
        self,
        candidates: Sequence[Dict[str, Any]],
        validation_queries: Sequence[Dict[str, Any]],
        encoder: Any,
        dataset_name: str,
        seed: int = 42,
        candidate_set_count: int = 100,
        top_m: int = 10,
        epsilon: float = 0.11,
        delta: float = 0.05,
        max_rounds: int = 100,
        embedding_cache_dir: Optional[Path] = None,
    ) -> None:
        if not candidates or not validation_queries:
            raise ValueError("CASE requires non-empty candidates and validation queries")
        if min(candidate_set_count, top_m, max_rounds) <= 0:
            raise ValueError("CASE candidate sets, top-m and max rounds must be positive")
        if top_m > candidate_set_count:
            raise ValueError("CASE top-m cannot exceed candidate-set count")
        if epsilon < 0 or not 0 < delta < 1:
            raise ValueError("CASE requires epsilon >= 0 and 0 < delta < 1")
        self.candidates = list(candidates)
        self.validation_queries = list(validation_queries)
        self.encoder = encoder
        self.dataset_name = dataset_name
        self.seed = seed
        self.candidate_set_count = candidate_set_count
        self.top_m = top_m
        self.epsilon = epsilon
        self.delta = delta
        self.max_rounds = max_rounds
        self.embedding_cache_dir = Path(embedding_cache_dir) if embedding_cache_dir else None
        self.candidate_embeddings, self.validation_embeddings = self._load_or_encode()

    def _fingerprint(self) -> str:
        digest = hashlib.sha256(str(self.encoder.cache_key).encode("utf-8"))
        for collection in (self.candidates, self.validation_queries):
            digest.update(b"\xff")
            for index, item in enumerate(collection):
                digest.update(str(item.get("id", index)).encode("utf-8"))
                digest.update(b"\0")
                digest.update(input_to_text(item["input"]).encode("utf-8"))
                digest.update(b"\0")
        return digest.hexdigest()

    def _load_or_encode(self) -> tuple[np.ndarray, np.ndarray]:
        fingerprint = self._fingerprint()
        cache_path = None
        if self.embedding_cache_dir is not None:
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.dataset_name)
            cache_path = self.embedding_cache_dir / f"{safe_name}_{fingerprint[:20]}.npz"
            if cache_path.is_file():
                with np.load(cache_path, allow_pickle=False) as cached:
                    if str(cached["fingerprint"].item()) == fingerprint:
                        return cached["candidates"], cached["validation"]

        candidate_texts = [input_to_text(item["input"]) for item in self.candidates]
        validation_texts = [input_to_text(item["input"]) for item in self.validation_queries]
        candidate_embeddings = np.asarray(self.encoder.encode(candidate_texts), dtype=np.float32)
        validation_embeddings = np.asarray(self.encoder.encode(validation_texts), dtype=np.float32)
        if candidate_embeddings.ndim != 2 or validation_embeddings.ndim != 2:
            raise ValueError("CASE encoder must return two-dimensional embeddings")
        candidate_embeddings /= np.maximum(
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True), 1e-12
        )
        validation_embeddings /= np.maximum(
            np.linalg.norm(validation_embeddings, axis=1, keepdims=True), 1e-12
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary, candidates=candidate_embeddings,
                validation=validation_embeddings, fingerprint=np.asarray(fingerprint),
            )
            temporary.replace(cache_path)
        return candidate_embeddings, validation_embeddings

    def _build_candidate_sets(self, num_shots: int) -> tuple[List[List[int]], np.ndarray]:
        if num_shots <= 0 or num_shots > len(self.candidates):
            raise ValueError("Invalid CASE num_shots for the available candidate pool")
        # 原 CASE 用 k-means 分成 k 组，并从每组各抽一条，保证每个 arm 同时具备
        # 语义覆盖度和准确的 k-shot 大小。
        labels = self._kmeans(self.candidate_embeddings, num_shots)
        groups = [np.flatnonzero(labels == cluster).tolist() for cluster in range(num_shots)]
        rng = random.Random(self.seed)
        sets: List[List[int]] = []
        seen = set()
        attempts = 0
        max_attempts = self.candidate_set_count * 100
        while len(sets) < self.candidate_set_count and attempts < max_attempts:
            indices = tuple(rng.choice(group) for group in groups)
            attempts += 1
            if indices not in seen:
                seen.add(indices)
                sets.append(list(indices))
        if len(sets) < self.candidate_set_count:
            raise ValueError(
                f"Could only construct {len(sets)} unique CASE arms; "
                f"requested {self.candidate_set_count}"
            )

        similarities = self.candidate_embeddings @ self.validation_embeddings.T
        # 与上游实现一致：一个 arm 的每个维度，是对应 exemplar 对全部验证 query
        # cosine similarity 的均值；X 的形状为 [num_shots, num_arms]。
        features = np.asarray(
            [[float(similarities[index].mean()) for index in indices] for indices in sets],
            dtype=np.float64,
        ).T
        return sets, features

    def _kmeans(self, embeddings: np.ndarray, cluster_count: int) -> np.ndarray:
        """仅用 NumPy 实现确定性 k-means++，避免给固定推理环境新增 sklearn。"""

        rng = np.random.default_rng(self.seed)
        centers = [embeddings[int(rng.integers(len(embeddings)))]]
        closest_squared = np.sum((embeddings - centers[0]) ** 2, axis=1)
        for _ in range(1, cluster_count):
            total = float(closest_squared.sum())
            if total <= 1e-12:
                used = {int(np.argmin(np.sum((embeddings - center) ** 2, axis=1))) for center in centers}
                index = next((i for i in range(len(embeddings)) if i not in used), 0)
            else:
                index = int(rng.choice(len(embeddings), p=closest_squared / total))
            centers.append(embeddings[index])
            distance = np.sum((embeddings - embeddings[index]) ** 2, axis=1)
            closest_squared = np.minimum(closest_squared, distance)
        centers_array = np.asarray(centers, dtype=np.float32)

        labels = np.zeros(len(embeddings), dtype=np.int64)
        for _ in range(100):
            distances = np.sum(
                (embeddings[:, None, :] - centers_array[None, :, :]) ** 2, axis=2
            )
            new_labels = np.argmin(distances, axis=1)
            # 极端情况下空簇会破坏“每簇抽一条”的 CASE 候选集合构造；将当前
            # 误差最大的点移入空簇，保证所有 shot 位都有候选。
            for cluster in range(cluster_count):
                if not np.any(new_labels == cluster):
                    assigned_distance = distances[np.arange(len(embeddings)), new_labels]
                    new_labels[int(np.argmax(assigned_distance))] = cluster
            new_centers = np.asarray(
                [embeddings[new_labels == cluster].mean(axis=0) for cluster in range(cluster_count)],
                dtype=np.float32,
            )
            if np.array_equal(labels, new_labels) or np.allclose(centers_array, new_centers):
                labels = new_labels
                break
            labels, centers_array = new_labels, new_centers
        return labels

    def select(
        self,
        num_shots: int,
        reward_function: Callable[[Sequence[Dict[str, Any]], int], float],
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """自适应查询 arm reward，返回最终固定 demonstrations 和选择元数据。"""

        candidate_sets, features = self._build_candidate_sets(num_shots)
        arm_count = features.shape[1]
        top_m = min(self.top_m, arm_count - 1) if arm_count > 1 else 1
        gram = np.eye(features.shape[0], dtype=np.float64)
        target = np.zeros(features.shape[0], dtype=np.float64)
        pulls = np.zeros(arm_count, dtype=np.int64)
        reward_cache: Dict[int, float] = {}
        history = []

        def pull(arm: int) -> None:
            if arm not in reward_cache:
                demos = [self.candidates[index] for index in candidate_sets[arm]]
                reward_cache[arm] = float(reward_function(demos, arm))
            vector = features[:, arm]
            nonlocal gram, target
            gram += np.outer(vector, vector)
            target += reward_cache[arm] * vector
            pulls[arm] += 1

        # 先对特征空间做一个确定性的覆盖初始化，避免零均值时随机平局影响复现。
        initialization = np.linspace(0, arm_count - 1, num=min(features.shape[0] + 1, arm_count), dtype=int)
        for arm in np.unique(initialization):
            pull(int(arm))

        stopped = False
        for round_index in range(self.max_rounds):
            inverse = np.linalg.inv(gram)
            theta = inverse @ target
            means = theta @ features
            ranked = np.argsort(-means, kind="stable")
            accepted = ranked[:top_m]
            rejected = ranked[top_m:]
            if not len(rejected):
                stopped = True
                break

            beta = np.log((np.log(max(2, int(pulls.sum()))) + 1.0) / self.delta)
            worst_pair = None
            worst_gap_index = -np.inf
            for inside in accepted:
                for outside in rejected:
                    difference = features[:, outside] - features[:, inside]
                    uncertainty = 0.5 * np.sqrt(
                        max(0.0, float(difference @ inverse @ difference)) * 2.0 * beta
                    )
                    gap_index = float(means[outside] - means[inside] + uncertainty)
                    if gap_index > worst_gap_index:
                        worst_gap_index = gap_index
                        worst_pair = (int(inside), int(outside), difference)
            history.append({
                "round": round_index + 1,
                "pulls": int(pulls.sum()),
                "gap_index": float(worst_gap_index),
            })
            if worst_gap_index <= self.epsilon:
                stopped = True
                break

            # CASE 的 greedy sampling rule：选择一次观测后最能降低当前最难区分
            # inside/outside pair 不确定性的 arm。
            assert worst_pair is not None
            direction = worst_pair[2]
            best_arm = 0
            best_uncertainty = np.inf
            for arm in range(arm_count):
                vector = features[:, arm]
                updated_inverse = inverse - np.outer(inverse @ vector, inverse @ vector) / (
                    1.0 + float(vector @ inverse @ vector)
                )
                remaining = float(direction @ updated_inverse @ direction)
                if remaining < best_uncertainty:
                    best_uncertainty = remaining
                    best_arm = arm
            pull(best_arm)

        inverse = np.linalg.inv(gram)
        means = (inverse @ target) @ features
        finalists = np.argsort(-means, kind="stable")[:top_m]
        # 上游最后会完整验证 top-m arms，再取验证准确率最高者。
        for arm in finalists:
            if int(arm) not in reward_cache:
                demos = [self.candidates[index] for index in candidate_sets[int(arm)]]
                reward_cache[int(arm)] = float(reward_function(demos, int(arm)))
        selected_arm = min(
            (int(arm) for arm in finalists),
            key=lambda arm: (-reward_cache[arm], arm),
        )
        selected = []
        for position, candidate_index in enumerate(candidate_sets[selected_arm], start=1):
            item = dict(self.candidates[candidate_index])
            item.update({
                "case_arm": selected_arm,
                "case_validation_accuracy": reward_cache[selected_arm],
                "prompt_position": position,
            })
            selected.append(item)
        metadata = {
            "algorithm": "case-gap-index-linear-bandit-v1",
            "dataset": self.dataset_name,
            "num_shots": num_shots,
            "seed": self.seed,
            "demonstration_pool_size": len(self.candidates),
            "validation_size": len(self.validation_queries),
            "candidate_set_count": self.candidate_set_count,
            "top_m": top_m,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "max_rounds": self.max_rounds,
            "stopped_by_gap": stopped,
            "unique_arms_scored": len(reward_cache),
            "total_bandit_pulls": int(pulls.sum()),
            "selected_arm": selected_arm,
            "selected_validation_accuracy": reward_cache[selected_arm],
            "history": history,
        }
        return selected, metadata


def load_case_selection(path: Path, dataset: str, num_shots: int) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """读取并严格校验离线 CASE 选择产物。"""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    selected = payload.get("demonstrations", [])
    if metadata.get("algorithm") != "case-gap-index-linear-bandit-v1":
        raise ValueError(f"Unsupported CASE artifact: {path}")
    if metadata.get("dataset") != dataset:
        raise ValueError(f"CASE artifact is for {metadata.get('dataset')}, not {dataset}")
    if int(metadata.get("num_shots", -1)) != num_shots or len(selected) != num_shots:
        raise ValueError(f"CASE artifact does not contain the requested {num_shots}-shot selection")
    return selected, metadata
