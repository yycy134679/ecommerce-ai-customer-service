"""CLI 和网页持有同一任务锁，使用同一引擎及指标。"""
import argparse
import asyncio
import signal

from ..config import load_settings
from ..db.database import Database
from .manager import EvaluationManager


async def wait_for_evaluation(storage, run_id, task):
    last = None
    while True:
        saved = storage.get_run(run_id)
        state = (saved["status"], saved["completed"], saved["failed"],
                 saved.get("generation_completed", 0), saved.get("generation_failed", 0), saved["message"])
        if state != last:
            print(state, flush=True)
            last = state
        if task.done():
            await task
            return
        await asyncio.wait({task}, timeout=3)


def main():
    parser = argparse.ArgumentParser(description="四策略RAG评估，与/rag-eval共用任务及历史")
    parser.add_argument("--mode", choices=("retrieval", "end_to_end"), default="retrieval", help="默认只评估检索；end_to_end 增加混合重排生成与裁判")
    parser.add_argument("--resume", help="继续指定运行ID，复用查询计划与已完成结果")
    parser.add_argument("--ids", nargs="+", help="指定题号；省略为全部300题")
    parser.add_argument("--buckets", nargs="+", help="指定分桶")
    args = parser.parse_args()
    settings = load_settings()
    manager = EvaluationManager(settings, Database(settings.database_url))
    handle = manager._lock()
    try:
        run = (manager.resume(args.resume, launch=False, _handle=handle) if args.resume
               else manager.create(ids=args.ids, buckets=args.buckets, mode=args.mode, launch=False, _handle=handle))
        print(f"运行 {run['id']}，检索 {run['total']} 个组合，生成评估 {run.get('generation_total', 0)} 题；网页 http://localhost:8000/rag-eval", flush=True)
        previous_handler = signal.getsignal(signal.SIGINT)

        def stop(signum, frame):
            manager.stop(run["id"])
            print("已请求停止，等待当前组合保存。", flush=True)

        signal.signal(signal.SIGINT, stop)
        async def execute():
            task = asyncio.create_task(manager.execute(run["id"]))
            await wait_for_evaluation(manager.storage, run["id"], task)

        try:
            asyncio.run(execute())
        finally:
            signal.signal(signal.SIGINT, previous_handler)
    finally:
        handle.close()


if __name__ == "__main__":
    main()
