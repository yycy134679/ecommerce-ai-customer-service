from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from pymilvus import MilvusClient


class VectorStore(Protocol):
    """向量库的最小接口；检索只依赖 id 和相似度。"""

    def ensure_collection(self) -> bool:
        """确保集合存在，返回本次是否新建了集合。"""

    def upsert(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None: ...

    def delete(self, ids: Sequence[int]) -> None: ...

    def search(self, vector: Sequence[float], limit: int) -> list[tuple[int, float]]: ...

    def count(self) -> int: ...


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemoryVectorStore:
    """测试与本地原型用的向量库；距离口径与 Milvus 的 COSINE 一致。"""

    def __init__(self, is_new: bool = False) -> None:
        self._vectors: dict[int, tuple[float, ...]] = {}
        self._is_new = is_new

    def ensure_collection(self) -> bool:
        created = self._is_new
        if created:
            self._vectors.clear()
            self._is_new = False
        return created

    def upsert(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("向量数量与 id 数量不一致")
        for item_id, vector in zip(ids, vectors):
            self._vectors[int(item_id)] = tuple(float(value) for value in vector)

    def delete(self, ids: Sequence[int]) -> None:
        for item_id in ids:
            self._vectors.pop(int(item_id), None)

    def search(self, vector: Sequence[float], limit: int) -> list[tuple[int, float]]:
        scored = [
            (item_id, cosine(vector, stored))
            for item_id, stored in self._vectors.items()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def count(self) -> int:
        return len(self._vectors)

    @property
    def ids(self) -> set[int]:
        return set(self._vectors)


class MilvusVectorStore:
    """Milvus 实现；真正连接延迟到第一次使用，应用启动不依赖 Milvus。"""

    def __init__(
        self,
        uri: str,
        collection: str,
        dimension: int = 1024,
        timeout: float = 10.0,
    ) -> None:
        self._uri = uri
        self._collection = collection
        self._dimension = dimension
        self._timeout = timeout
        self._client: MilvusClient | None = None

    def _get_client(self) -> MilvusClient:
        if self._client is None:
            self._client = MilvusClient(uri=self._uri, timeout=self._timeout)
        return self._client

    def ensure_collection(self) -> bool:
        client = self._get_client()
        if client.has_collection(self._collection, timeout=self._timeout):
            return False
        client.create_collection(
            collection_name=self._collection,
            dimension=self._dimension,
            primary_field_name="id",
            id_type="int",
            vector_field_name="vector",
            metric_type="COSINE",
            auto_id=False,
            consistency_level="Strong",
            enable_dynamic_field=False,
            timeout=self._timeout,
        )
        return True

    def upsert(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("向量数量与 id 数量不一致")
        if not ids:
            return
        client = self._get_client()
        client.upsert(
            self._collection,
            [
                {"id": int(item_id), "vector": list(vector)}
                for item_id, vector in zip(ids, vectors)
            ],
            timeout=self._timeout,
        )

    def delete(self, ids: Sequence[int]) -> None:
        if not ids:
            return
        self._get_client().delete(
            self._collection, ids=[int(item_id) for item_id in ids], timeout=self._timeout
        )

    def search(self, vector: Sequence[float], limit: int) -> list[tuple[int, float]]:
        client = self._get_client()
        result = client.search(
            self._collection,
            data=[list(vector)],
            limit=limit,
            search_params={"metric_type": "COSINE"},
            timeout=self._timeout,
        )
        if not result:
            return []
        return [
            (int(hit["id"]), float(hit["distance"]))
            for hit in result[0]
        ]

    def count(self) -> int:
        client = self._get_client()
        rows = client.query(
            self._collection,
            filter="",
            output_fields=["count(*)"],
            timeout=self._timeout,
        )
        return int(rows[0]["count(*)"]) if rows else 0
