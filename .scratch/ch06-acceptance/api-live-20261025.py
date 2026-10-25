import asyncio,json,uuid
from pathlib import Path
import httpx
OUT=Path('.scratch/ch06-acceptance/api-live-20261025.json')
results=[]
async def turn(client,session,text):
 r=await client.post('/chat/stream',json={'session_id':session,'message':text});r.raise_for_status()
 events=[]
 for block in r.text.replace('\r\n','\n').split('\n\n'):
  if 'event: ' not in block:continue
  name=next((line[7:] for line in block.splitlines() if line.startswith('event: ')),None)
  data='\n'.join(line[6:] for line in block.splitlines() if line.startswith('data: '))
  events.append({'event':name,'data':json.loads(data)})
 entry={'session_id':session,'question':text,'status':r.status_code,'events':events,'answer':''.join(e['data'].get('content','') for e in events if e['event']=='token')}
 results.append(entry);OUT.write_text(json.dumps(results,ensure_ascii=False,indent=2));print(json.dumps({'question':text,'session':session,'events':[e['event'] for e in events],'answer':entry['answer']},ensure_ascii=False),flush=True)
 assert any(e['event']=='done' for e in events), '应正常完成，不暂停或报错'
 return entry
async def main():
 async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=180) as c:
  policy=await turn(c,'ch06-policy-'+uuid.uuid4().hex[:8],'退货政策是什么？')
  assert not any(e['event']=='tool_start' and e['data'].get('name')=='query_order' for e in policy['events'])
  await turn(c,'ch06-signed-'+uuid.uuid4().hex[:8],'订单1002能退吗？')
  await turn(c,'ch06-weak-'+uuid.uuid4().hex[:8],'订单1003退款的跨境关税补偿按哪个汇率结算？')
  session='ch06-drift-'+uuid.uuid4().hex[:8]
  for text in ['订单1001快递到哪了？','它能退吗？','那它现在到哪了？']:
   await turn(c,session,text)
asyncio.run(main())
