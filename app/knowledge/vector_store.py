from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Protocol

from pymilvus import MilvusClient, DataType, Function, FunctionType, AnnSearchRequest, RRFRanker


class VectorStore(Protocol):
    """可重建的检索索引；返回主键与当前策略的排序分数。"""

    def ensure_collection(self) -> bool:
        """确保集合存在，返回本次是否新建了集合。"""

    def upsert(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None: ...

    def delete(self, ids: Sequence[int]) -> None: ...

    def search(self, vector: Sequence[float], limit: int) -> list[tuple[int, float]]: ...

    def upsert_documents(self, ids, vectors, texts, categories) -> None: ...

    def retrieve(self, vector, text, strategy, limit=50, category=None) -> list[tuple[int, float]]: ...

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
        self._documents = {}

    def ensure_collection(self) -> bool:
        created = self._is_new
        if created:
            self._vectors.clear()
            self._documents.clear()
            self._is_new = False
        return created

    def upsert(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("向量数量与 id 数量不一致")
        for item_id, vector in zip(ids, vectors):
            self._vectors[int(item_id)] = tuple(float(value) for value in vector)

    def upsert_documents(self, ids, vectors, texts, categories) -> None:
        self.upsert(ids, vectors)
        self._documents.update({i: (t, c) for i, t, c in zip(ids, texts, categories)})

    def retrieve(self, vector, text, strategy, limit=50, category=None):
        if strategy != "dense":
            raise NotImplementedError("内存库不模拟 Milvus BM25；四策略评估请连接 Milvus")
        hits = self.search(vector, len(self._vectors))
        return [(i, s) for i, s in hits if category is None or self._documents.get(i, (None, None))[1] == category][:limit]

    def delete(self, ids: Sequence[int]) -> None:
        for item_id in ids:
            self._vectors.pop(int(item_id), None)
            self._documents.pop(int(item_id), None)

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
        hybrid: bool = False,
        embedding_text_format: str = "standard",
    ) -> None:
        self._hybrid = hybrid
        self.embedding_text_format = embedding_text_format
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
            if self._hybrid:
                description = client.describe_collection(self._collection, timeout=self._timeout)
                fields = {field["name"] for field in description["fields"]}
                if not {"text", "category", "sparse"} <= fields:
                    raise RuntimeError("当前集合不支持 BM25，请将 MILVUS_COLLECTION 改为 knowledge_hybrid_v1 并重新建库；旧集合会保留")
            return False
        if self._hybrid:
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._dimension)
            schema.add_field("text", DataType.VARCHAR, max_length=65535,
                             enable_analyzer=True, analyzer_params={"type": "chinese"})
            schema.add_field("category", DataType.VARCHAR, max_length=1024)
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_function(Function(name="text_bm25", input_field_names=["text"],
                                         output_field_names=["sparse"], function_type=FunctionType.BM25))
            indexes = MilvusClient.prepare_index_params()
            indexes.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
            indexes.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
            client.create_collection(collection_name=self._collection, schema=schema,
                                     index_params=indexes, consistency_level="Strong", timeout=self._timeout)
            return True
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

    def upsert_documents(self, ids, vectors, texts, categories) -> None:
        if not self._hybrid:
            self.upsert(ids, vectors)
            return
        if not (len(ids) == len(vectors) == len(texts) == len(categories)):
            raise ValueError("知识块、向量、原文与分类数量不一致")
        if ids:
            self._get_client().upsert(self._collection, [
                {"id": int(i), "vector": list(v),
                 "text": t if self.embedding_text_format == "python-original" else t.casefold(), "category": c}
                for i, v, t, c in zip(ids, vectors, texts, categories)
            ], timeout=self._timeout)

    def retrieve(self, vector, text, strategy, limit=50, category=None):
        # JSON 字符串转义，禁止把用户输入直接拼成表达式。
        expr = "" if category is None else "category == " + json.dumps(category, ensure_ascii=False)
        dense = AnnSearchRequest(data=[list(vector)], anns_field="vector",
                                 param={"metric_type": "COSINE"}, limit=50, expr=expr)
        sparse = AnnSearchRequest(data=[text.casefold()], anns_field="sparse",
                                  param={"metric_type": "BM25"}, limit=50, expr=expr)
        client = self._get_client()
        if strategy in {"hybrid", "hybrid_rerank"}:
            result = client.hybrid_search(collection_name=self._collection,
                reqs=[dense, sparse], ranker=RRFRanker(k=60), limit=limit, timeout=self._timeout)
        else:
            field, data, metric = ("sparse", [text.casefold()], "BM25") if strategy == "bm25" else ("vector", [list(vector)], "COSINE")
            result = client.search(collection_name=self._collection, data=data, anns_field=field,
                filter=expr, limit=limit, search_params={"metric_type": metric}, timeout=self._timeout)
        return [(int(hit["id"]), float(hit["distance"])) for hit in result[0]] if result else []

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
            anns_field="vector",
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
