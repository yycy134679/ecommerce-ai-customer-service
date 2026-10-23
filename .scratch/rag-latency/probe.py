import asyncio,json,time
from pathlib import Path
from app.config import load_settings
from app.model import build_chat_model
from langchain_core.messages import HumanMessage

async def main():
 s=load_settings()
 model=build_chat_model(s).model_copy(update={'reasoning_effort':'none','extra_body':{'thinking':{'type':'disabled'},'include_reasoning':True}})
 observed={}
 async def hook(response):
  await response.aread()
  try:
   payload=response.json(); request=json.loads(response.request.content)
   observed.update(request_mode={k:request.get(k) for k in ['reasoning_effort','thinking','include_reasoning']},
                   reasoning_chars=sum(len(c.get('message',{}).get('reasoning_content') or '') for c in payload.get('choices',[])),usage=payload.get('usage'),http_status=response.status_code)
  except (ValueError,KeyError):pass
 model.root_async_client._client.event_hooks['response'].append(hook)
 start=time.perf_counter()
 result=await model.ainvoke([HumanMessage(content='请只回答：自动饮水机的滤芯通常需要定期更换。')])
 observed.update(seconds=time.perf_counter()-start,answer=result.content,model=s.llm_model)
 Path('.scratch/rag-latency/thinking-probe.json').write_text(json.dumps(observed,ensure_ascii=False,indent=2))
 print(json.dumps(observed,ensure_ascii=False,indent=2))
asyncio.run(main())
