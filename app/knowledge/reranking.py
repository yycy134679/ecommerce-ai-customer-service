"""重排分数由服务商返回；失败时不偷偷退回其他检索策略。"""
import httpx


class RemoteReranker:
    def __init__(self, base_url: str, api_key: str, model: str = "BAAI/bge-reranker-v2-m3", timeout: float = 30):
        self.base_url, self.api_key, self.model, self.timeout = base_url, api_key, model, timeout

    def rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        from ..flywheel.observability import external_observation
        with external_observation("rerank", input={"query": query, "documents": documents}, model=self.model, kind="retriever") as observation:
            ranked = self._rank(query, documents)
            if observation is not None:
                observation.update(output=ranked)
            return ranked

    def _rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        if not documents:
            return []
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self.base_url.rstrip("/") + "/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "query": query, "documents": documents,
                      "top_n": min(10, len(documents)), "return_documents": False})
            response.raise_for_status()
            results = response.json()["results"]
        ranked = [(int(r["index"]), float(r["relevance_score"])) for r in results]
        if len({i for i, _ in ranked}) != len(ranked) or any(i < 0 or i >= len(documents) or not 0 <= s <= 1 for i, s in ranked):
            raise ValueError("重排接口返回了无效索引或分数")
        return sorted(ranked, key=lambda x: x[1], reverse=True)[:10]


def edge_order(items: list) -> list:
    """排名 1 放首位、排名 2 放末位，其他知识向中间排列。"""
    return items[::2] + list(reversed(items[1::2]))
