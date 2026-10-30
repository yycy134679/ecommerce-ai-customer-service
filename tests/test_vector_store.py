from app.knowledge.vector_store import MilvusVectorStore


class FakeMilvusClient:
    def __init__(self, exists: bool = False) -> None:
        self.exists = exists
        self.created: dict | None = None

    def has_collection(self, collection_name: str, timeout: float) -> bool:
        return self.exists

    def create_collection(self, **kwargs):
        self.created = kwargs


def test_milvus_collection_contract_disables_dynamic_fields():
    store = MilvusVectorStore("http://127.0.0.1:19530", "knowledge")
    client = FakeMilvusClient()
    store._client = client

    assert store.ensure_collection() is True
    assert client.created is not None
    assert client.created["collection_name"] == "knowledge"
    assert client.created["dimension"] == 1024
    assert client.created["primary_field_name"] == "id"
    assert client.created["id_type"] == "int"
    assert client.created["vector_field_name"] == "vector"
    assert client.created["metric_type"] == "COSINE"
    assert client.created["auto_id"] is False
    assert client.created["consistency_level"] == "Strong"
    assert client.created["enable_dynamic_field"] is False


def test_milvus_existing_collection_is_not_recreated():
    store = MilvusVectorStore("http://127.0.0.1:19530", "knowledge")
    client = FakeMilvusClient(exists=True)
    store._client = client

    assert store.ensure_collection() is False
    assert client.created is None


def test_dense_search_specifies_field_in_multi_vector_collection():
    class Client:
        def search(self, *args, **kwargs):
            assert kwargs["anns_field"] == "vector"
            return [[{"id": 1, "distance": .8}]]
    store = MilvusVectorStore("http://localhost:19530", "knowledge", hybrid=True)
    store._client = Client()
    assert store.search([1.0, 0.0], 10) == [(1, .8)]


def test_original_index_text_retains_source_case():
    class Client:
        def upsert(self, collection, rows, timeout):
            self.rows = rows
    store = MilvusVectorStore("http://localhost:19530", "knowledge", hybrid=True,
                              embedding_text_format="python-original")
    store._client = Client()
    store.upsert_documents([1], [[0.1]], ["型号 MH-LP100"], ["规格"])
    assert store._client.rows[0]["text"] == "型号 MH-LP100"
