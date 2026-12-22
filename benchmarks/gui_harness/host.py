"""Launch an unmodified SkyDive cockpit. The policy lives outside the simulator process."""
import time,os,sys,asyncio,socket,json,uvicorn
from pathlib import Path
from freefall.sim.adapters.registry import create_adapter
from freefall.sim.cockpit_server import create_cockpit_app
alias,bench,task,seed=sys.argv[1:]
base=Path('state')
def file(ext):return base/f'{alias}.{ext}'
def write(ext,data):
 tmp=file(ext+'.tmp');tmp.write_text(json.dumps(data));tmp.replace(file(ext))
for name in ['ready','start','finish','verdict','reset','stop']:file(name).unlink(missing_ok=True)
if bench=='robodojo':os.environ['LD_PRELOAD']='/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/lib/x86_64-linux-gnu/libgcc_s.so.1'
a=create_adapter(bench,task,backend='real',sim_python=os.environ['ANYRUA_'+bench.upper()+'_PYTHON'])
app=create_cockpit_app(a)
c=app.state.controller
sock=socket.socket();sock.bind(('127.0.0.1',0))
port=sock.getsockname()[1]
provider='zhipu:glm-4.6v'
async def setup(value):
 async with c.lock:
  s=a.reset(seed=int(value))
  assert s.benchmark==bench and s.backend.startswith('real-') and not s.objects and not s.show_segmentation and s.meta['control_source']=='rgbd'
  assert not s.success
  c.stop_pad()
  a._last_visual_gesture=None;c.last_click_result=None;c._latest_jpegs.clear()
  c.agent_state.update(status='idle',error='',last_cursor_xy=None,last_click_xy=None,last_srl='',action_log=[],provider=provider)
  file('verdict').unlink(missing_ok=True)
  file('start').unlink(missing_ok=True)
  c.last_error=None
  print('ready',alias,s.task_description,flush=True)
  write('ready',{'port':port,'goal':s.task_description,'backend':s.backend,'seed':int(value),'task':task,'initial_success':bool(s.success)})
async def run(ctrl,provider,prompt,**kw):
 assert provider=='zhipu:glm-4.6v'
 file('finish').unlink(missing_ok=True)
 write('start',{'provider':provider,'prompt':prompt})
 while not file('finish').exists():await asyncio.sleep(.08)
 if not json.loads(file('finish').read_text())['completed']:raise ValueError("Interrupted")
 async with ctrl.lock:
  if a.rtc_status()['queue_depth']:raise ValueError("Still moving")
  verdict=a.evaluate_episode()
  write('verdict',dict(benchmark=bench,task=task,seed=int(seed),success=verdict))
  print('terminal',verdict,flush=True)
c.agent_runner=run
class Log:
 async def __call__(self,scope,receive,send):
  if scope['type']!='http' or scope['method']!='POST' or scope['path'] not in ('/api/click_steer','/api/drag_move','/api/srl','/api/action','/api/agent/run'):
   return await app(scope,receive,send)
  record={'time':time.time(),'path':scope['path']}
  async def req():
   data=await receive()
   if data.get('body'):record['data']=json.loads(data['body'])
   return data
  async def resp(data):
   if data['type']=='http.response.start':
    record['status']=data['status']
    with file('http').open('a') as f:f.write(json.dumps(record)+'\n')
   await send(data)
  await app(scope,req,resp)
server=uvicorn.Server(uvicorn.Config(Log(),log_level='warning',access_log=False,loop='asyncio',ws_per_message_deflate=False))
async def main():
 global seed
 runner=asyncio.create_task(server.serve(sockets=[sock]))
 while not server.started:await asyncio.sleep(.02)
 await setup(seed)
 while not file('stop').exists():
  if file('measure').exists():
   async with c.lock:
    if a.rtc_status()['queue_depth']==0:
     robot=a.get_robot_state()
     measurement=dict(tcp_mm={k:[round(float(v)*1000,3) for v in arm.eef_pos] for k,arm in robot.arms.items()},grip={k:round(float(arm.gripper_open),4) for k,arm in robot.arms.items()},motion=c.motions.get(),step=robot.step_index)
     with file('audit').open('a') as fp:fp.write(json.dumps(measurement)+'\n')
     file('measure').unlink()
  if file('reset').exists():
   seed=int(file('reset').read_text());file('reset').unlink();file('ready').unlink(missing_ok=True)
   if c.agent_task and not c.agent_task.done():
    c.agent_task.cancel();await asyncio.gather(c.agent_task,return_exceptions=True)
   await setup(seed)
  await asyncio.sleep(.075)
 server.should_exit=True;await runner
try:asyncio.run(main())
finally:a.close()
