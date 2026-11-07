"""浏览器测试使用的隔离历史评估服务，不构造或调用模型。"""
import socket
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles

from app.api.rag_eval_routes import router
from app.config import Settings
from app.rag_eval.manager import EvaluationManager
from tests.test_claim_ledger import result_record, run_record
from tests.test_rag_eval import small_case

root = Path(tempfile.mkdtemp(prefix="customer-service-ledger-browser-"))
settings = Settings(_env_file=None, llm_base_url="http://upstream.invalid/v1", llm_api_key="test-key",
                    llm_model="test-model", embedding_api_key="test-key", database_url="sqlite+pysqlite:///:memory:",
                    rag_eval_dir=root)
manager = EvaluationManager(settings, None)
for modern, rid in ((False, "old"), (True, "new")):
    run = run_record(rid, modern)
    ids = ["T1", *[f"N{i:02}" for i in range(24)]] if modern else ["T1"]
    run["snapshot"]["cases"] = [{**small_case(), "id": cid, "query": f"宠物商品退货时效和赠品规定：{cid}"} for cid in ids]
    run["total"] = len(ids) * 4
    run["completed"] = run["total"]
    run["retrieved"] = run["total"]
    run["generation_total"] = len(ids) if modern else 0
    run["generation_completed"] = len(ids) if modern else 0
    manager.storage.save_run(run)
    for cid in ids:
        for strategy in (["hybrid_rerank"] if modern else ["dense", "bm25", "hybrid", "hybrid_rerank"]):
            result = result_record(modern, strategy, cid)
            if modern:
                result["judgment"]["rubric_version"] = "evidence-statements-v3"
            if modern and cid == "T1":
                result["generation"]["answer"] += '\n<img src=x onerror="window.ledgerUnsafe=true">\n' + "历史答案中的其他说明。\n" * 12
                result["generation"]["sources"][0]["answer"] += "\n退货需满足完好条件，未承诺到账日期，也未规定赠品。" * 30
            manager.storage.save_result(rid, result)

def no_paid_run(*args, **kwargs):
    raise RuntimeError("浏览器台账测试禁止启动评估")
manager.create = no_paid_run
manager.resume = no_paid_run
app = FastAPI()
app.state.settings, app.state.rag_eval = settings, manager
app.include_router(router)
web = Path(__file__).resolve().parents[2] / "app" / "web"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/rag-eval")
def page():
    return FileResponse(web / "rag-eval.html")

app.mount("/", StaticFiles(directory=web))
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
print(f"LEDGER_URL=http://127.0.0.1:{sock.getsockname()[1]}", flush=True)
uvicorn.Server(uvicorn.Config(app, log_level="error")).run(sockets=[sock])
