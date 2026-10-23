"""CLI 和网页持有同一任务锁，使用同一引擎及指标。"""
import argparse
import time

from ..config import load_settings
from ..db.database import Database
from .manager import EvaluationManager


def main():
    parser = argparse.ArgumentParser(description="四策略RAG评估，与/rag-eval共用任务及历史")
    parser.add_argument("--resume", help="继续指定运行ID，复用查询计划与已完成结果")
    parser.add_argument("--ids", nargs="+", help="指定题号；省略为全部300题")
    parser.add_argument("--buckets", nargs="+", help="指定分桶")
    args = parser.parse_args()
    settings = load_settings()
    manager = EvaluationManager(settings, Database(settings.database_url))
    run = manager.resume(args.resume) if args.resume else manager.create(ids=args.ids, buckets=args.buckets)
    print(f"运行 {run['id']}，共 {run['total']} 个组合；网页 http://localhost:8000/rag-eval", flush=True)
    last = None
    try:
        while True:
            run = manager.storage.get_run(run["id"])
            state = (run["status"], run["completed"], run["failed"], run["message"])
            if state != last:
                print(state, flush=True)
                last = state
            if run["status"] not in {"queued", "running"}:
                break
            time.sleep(3)
    except KeyboardInterrupt:
        manager.stop(run["id"])
        print("已请求停止，等待当前组合保存。", flush=True)
        while manager.storage.get_run(run["id"])["status"] in {"queued", "running"}:
            time.sleep(1)


if __name__ == "__main__":
    main()
