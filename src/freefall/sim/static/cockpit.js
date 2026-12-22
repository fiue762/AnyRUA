'use strict';
const $=id=>document.getElementById(id), colors={left:'#64D2FF',right:'#FF9F0A'};
let state={},agent={},toastTimer;
let promptEdited=false, promptBenchmark=null;
const defaultHint=$('pipeline').textContent;
let heightMode=false;
const pipelineHint=()=>heightMode?'Z drag · Up to lift · Down to lower · Triple-click grip':defaultHint;
$('prompt').addEventListener('input',()=>{promptEdited=true});
function toast(message){$('error').textContent=message;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('error').textContent='',6000)}
async function post(path,data){try{const r=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const p=await r.json();if(!r.ok||p.error)throw Error(p.error||r.statusText);if(p.state)update(p);return p}catch(e){toast(e.message)}}
const action=(action,value)=>post('action',{action,value});
function button(label,fn){const b=document.createElement('button');b.textContent=label;b.onclick=fn;return b}
for(const id of ['left','right']){
 const card=document.createElement('article');card.className='card wrist '+id+'-arm';card.id=id+'-card';
 card.innerHTML=`<div class="bar"><strong><i></i>${id[0].toUpperCase()+id.slice(1)} Wrist</strong><span class="telemetry" id="${id}-tau">τ — Ready</span></div><div class="viewport"><img id="${id}-wrist-img" alt="Live ${id} wrist camera" draggable="false"><svg class="reticle" viewBox="0 0 160 160" fill="none" stroke="currentColor" stroke-width="1.2"><circle cx="80" cy="80" r="61" opacity=".22"/><circle cx="80" cy="80" r="53" opacity=".8"/><circle cx="80" cy="80" r="43" opacity=".45"/><path d="M80 13v29M80 118v29M13 80h29M118 80h29M76 80h8M80 76v8" stroke="#e2edf9" opacity=".8"/></svg><span class="hud bottom right" id="${id}-open">Open —</span></div>`;
 $('wrists').append(card);
}
const videoStreams={},pending={},decoding={};
const cameraImage=cam=>$(cam==='head'?'head-img':cam.replace('_','-')+'-img');
for(const cam of ['head','left_wrist','right_wrist']){
 const img=cameraImage(cam),canvas=document.createElement('canvas');
 canvas.id=img.id;canvas.className=img.className;canvas.setAttribute('aria-label',img.alt);
 canvas.style.cssText='object-fit:contain;width:100%;height:100%';
 canvas.width=0;canvas.height=0;img.replaceWith(canvas);
}
async function pump(cam){
 if(decoding[cam])return;decoding[cam]=true;
 try{while(pending[cam]){
  const blob=pending[cam];pending[cam]=null;
  const bmp=await createImageBitmap(blob);
  try{const canvas=cameraImage(cam);if(canvas.width!==bmp.width)canvas.width=bmp.width;if(canvas.height!==bmp.height)canvas.height=bmp.height;
   canvas.getContext('2d').drawImage(bmp,0,0,canvas.width,canvas.height);canvas.classList.add('loaded');
  }finally{bmp.close()}
 }}catch(e){videoStreams[cam]?.close()}finally{decoding[cam]=false}
}
function syncVideo(){
 if(typeof createImageBitmap!=='function')return;
 const cameras=['head',...Object.keys(state.arms||{}).filter(a=>a==='left'||a==='right').map(a=>a+'_wrist')];
 for(const [cam,ws] of Object.entries(videoStreams))if(!cameras.includes(cam)){delete videoStreams[cam];ws.close()}
 for(const cam of cameras){if(videoStreams[cam])continue;
  const ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws/video/${cam}`);
  videoStreams[cam]=ws;ws.binaryType='blob';
  ws.onmessage=ev=>{pending[cam]=ev.data;pump(cam)};
  ws.onerror=()=>ws.close();
  ws.onclose=()=>{if(videoStreams[cam]===ws){delete videoStreams[cam];setTimeout(syncVideo,1000)}};
 }
}
function legacyFrame(cam,frame){
 if(videoStreams[cam]?.readyState===WebSocket.OPEN)return;
 const img=new Image();img.onload=()=>{const canvas=cameraImage(cam);if(!canvas)return;canvas.width=img.width;canvas.height=img.height;canvas.getContext('2d').drawImage(img,0,0);canvas.classList.add('loaded')};img.src='data:image/jpeg;base64,'+frame;
}
for(const [i,id] of ['left','right','dual'].entries()){const b=button(`${id[0].toUpperCase()+id.slice(1)}`,()=>action('set_arm',id));b.dataset.arm=id;$('arms').append(b)}
for(const [id,label] of [['micro','2 mm'],['fine','2 cm'],['med','6 cm'],['fast','14 cm']]){const b=button(label,()=>action('set_scale',id));b.dataset.scale=id;$('scales').append(b)}
for(const row of [[['toggle_grip','SPACE TOGGLE'],['grasp','G CLOSE'],['release','V RELEASE']],[['ready','H READY'],['retract','T RETRACT'],['up','Q UP'],['down','E DOWN']],[['yaw_minus','− YAW'],['yaw_plus','YAW +'],['pitch_minus','− PITCH'],['pitch_plus','PITCH +'],['roll_minus','− ROLL'],['roll_plus','ROLL +']]]){const div=document.createElement('div');for(const [id,label] of row){const b=button(label,()=>action(id));const labels={toggle_grip:['Toggle','Space'],grasp:['Grasp','G'],release:['Release','V'],ready:['Ready','H'],retract:['Retract','T'],up:['Up','Q'],down:['Down','E'],yaw_minus:['Yaw −',''],yaw_plus:['Yaw +',''],pitch_minus:['Pitch −',''],pitch_plus:['Pitch +',''],roll_minus:['Roll −',''],roll_plus:['Roll +','']};const [title,key]=labels[id];b.replaceChildren(document.createTextNode(title));if(key){const k=document.createElement('kbd');k.textContent=key;b.append(k)}b.id=id;div.append(b)}$('matrix').append(div)}
document.querySelectorAll('[data-action]').forEach(b=>b.onclick=()=>action(b.dataset.action));
$('execute').onclick=()=>post('srl',{command:$('srl-input').value});$('srl-input').onkeydown=e=>{if(e.key==='Enter')$('execute').click()};
for(const v of ['zhipu:glm-4.6v','zhipu:glm-4.5v','chatgpt:gpt-6-astra','openai:gpt-6-luna','anthropic:claude-haiku-5-5','gemini:gemini-3.1-flash-lite','openrouter:google/gemini-3.1-flash-lite','ollama:qwen2.5vl'])$('providers').append(new Option(v,v));
$('run').onclick=()=>agent.status==='running'?post('agent/stop',{}):post('agent/run',{provider:$('provider').value,prompt:$('prompt').value});
const safeBackend=backend=>state.meta?.remote_worker||backend==='remote'?'remote':'real';
$('task')?.addEventListener('change',()=>{if(state.benchmark&&!state.meta?.remote_worker)post('benchmark',{benchmark:state.benchmark,backend:safeBackend(state.backend),task:$('task').value})});
const mm=a=>(a?.eef_pos||[]).map(v=>Math.round(v*1000)).join(', ');
const twin = new TwinMotion();
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let poseSocket, poseRetry, poseEnabled=false, lastSerial=-1;
const freezeTwin = () => state.e_hold || !state.armed || state.dry_run || document.hidden || reducedMotion.matches;
function closePose() {
 clearTimeout(poseRetry);
 const ws=poseSocket;
 poseSocket=null;
 if(ws)ws.close();
 twin.duration=0;
 twin.samples=[];
}
function openPose() {
 if(!poseEnabled || poseSocket || document.hidden)return;
 const ws=poseSocket=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws/pose');
 ws.onmessage=e=>{
  if(ws!==poseSocket || state.e_hold || !state.armed || state.dry_run)return;
  const p=JSON.parse(e.data);
  if(p.benchmark!==state.benchmark || p.task!==state.task_name || p.tick<=state.step_index)return;
  twin.accept(p.links,p.tick,performance.now(),true,freezeTwin());
 };
 ws.onclose=()=>{
  if(ws!==poseSocket)return;
  poseSocket=null;
  poseRetry=setTimeout(openPose,1000);
 };
 ws.onerror=()=>ws.close();
}
document.addEventListener('visibilitychange',()=>document.hidden?closePose():openPose());
function update(p){
 if(p.serial && p.serial<=lastSerial){
  // An HTTP acknowledgement can beat the matching legacy JPEG packet.
  if(p.serial===lastSerial)for(const [cam,frame] of Object.entries(p.frames||{}))legacyFrame(cam,frame);
  return;
 }
 if(p.serial)lastSerial=p.serial;
 const prev=state;
 state=p.state||state;agent=p.agent||agent;
 const links=Object.fromEntries(Object.entries(state.arms||{}).map(([k,a])=>[k,a.link_positions||[]]));
 const reset=prev.benchmark!==state.benchmark || prev.task_name!==state.task_name ||
    state.step_index<prev.step_index || prev.backend!==state.backend || prev.armed!==state.armed ||
    prev.e_hold!==state.e_hold || prev.dry_run!==state.dry_run;
 if(reset){cancelHeadGesture();twin.reset(links)}
 twin.accept(links,state.step_index,performance.now(),false,freezeTwin());
 const enabled=Boolean(p.perf?.pose_stream);
 if(reset || poseEnabled!==enabled){
  closePose();
  poseEnabled=enabled;
  openPose();
 }
 $('srl-input').placeholder=agent.status==='running'&&agent.last_srl?agent.last_srl:'Press / to enter a command…';
 if(p.providers){apiCatalog=p.providers;apiStatus()}
 if(!providerInitialized&&p.agent?.provider){$('provider').value=p.agent.provider;providerInitialized=true;apiStatus()}
 if(p.models){const values=p.models.map(m=>m.provider||m.id||m.name).filter(Boolean);for(const v of values)if(![...$('providers').options].some(o=>o.value===v))$('providers').append(new Option(v,v))}
 if(!headDown&&p.last_click_result){const r=p.last_click_result,vec=(v,scale,digits=2)=>Array.isArray(v)?v.map(x=>(x*scale).toFixed(digits)).join(','):'—';$('pipeline').textContent=`CLICK ${r.camera} (${Math.round(r.u)},${Math.round(r.v)}) → DEPTH ${Number(r.depth_m).toFixed(2)}m → 3D [${vec(r.world_target_m,1,3)}] → Δp ${vec(r.applied_delta_m,100)}cm → ${r.goal_error_m==null?r.message:'TCP error '+(r.goal_error_m*1000).toFixed(1)+' mm'}`}
 if(!headDown&&p.last_click_result===null&&!p.rtc?.queue_depth){$('pipeline').textContent=pipelineHint()}
 const jog=state.meta?.jog;
 if(!headDown&&jog&&!jog.pending)$('pipeline').textContent=`JOG ${jog.arm} · TCP error ${jog.error_mm.toFixed(2)} mm · angle error ${jog.angle_error_deg.toFixed(2)}°`;
 $('step-info').textContent=`${Math.round(state.step_scale_cm*10)} mm · ${state.step_scale==='micro'?1:5}° buttons`;
 keyMoving=Boolean(p.rtc?.queue_depth);
 if(!keyMoving&&p.motion&&['failed','timeout','rejected','interrupted'].includes(p.motion.status)){
  $('pipeline').textContent=p.motion.status.toUpperCase()+' · '+p.motion.code.replaceAll('_',' ');
 }
 if(keyMoving){
  const control=({osc:'OSC',joint_plan:'Joint plan',ik:'IK'})[p.rtc.mode]||'RTC';
  $('pipeline').textContent=control+' #'+p.rtc.active_chunk_id+' · moving'+(p.perf?.pad_buffered?' · next input ready':'');
 }

 syncVideo();
 for(const [name,frame] of Object.entries(p.frames||{}))legacyFrame(name,frame);
 $('engine').textContent=state.engine_label||state.benchmark||'Connecting';
 $('engine').title=$('engine').textContent;
 $('rate').textContent=p.perf?.fps>0?`${Math.round(p.perf.fps)} fps`:'— fps';
 const backend=state.backend||'',remote=state.meta?.remote_worker||backend==='remote'||state.remote_worker_connected===true||state.remote_worker?.connected===true;
 $('transport-pill').textContent=remote?'REMOTE':backend.startsWith('real')?(/gpu|sapien/i.test(backend)?'REAL GPU':'REAL SIM'):'LOCAL';
 $('transport-pill').classList.toggle('remote',remote);
 $('env-badge').classList.toggle('connected',!!state.benchmark);
 $('task').disabled=!!state.meta?.remote_worker;const tasks=state.available_tasks||[];if(JSON.stringify([...$('task').options].map(o=>o.value))!==JSON.stringify(tasks))$('task').replaceChildren(...tasks.map(t=>new Option(t,t)));$('task').value=state.task_name||'';
 if(promptBenchmark!==state.benchmark+'/'+state.task_name){if(!promptEdited)$('prompt').value=state.task_description||p.benchmarks?.[state.benchmark]?.default_prompt||'';promptBenchmark=state.benchmark+'/'+state.task_name;promptEdited=false}

 $('status').textContent=agent.status||'Idle';document.querySelector('.intelligence').classList.toggle('running',agent.status==='running');$('last-command').classList.toggle('success',!!state.success);$('run').textContent=agent.status==='running'?'■ Stop':'▶ SkyDive';
 $('arm').textContent=state.armed?'Disarm':'Arm';$('arm').className=state.armed?'amber':'green';$('dry').classList.toggle('selected',!!state.dry_run);$('hold').setAttribute('aria-pressed',!!state.e_hold);
 $('steer').textContent='Click to Steer '+(state.click_to_steer?'On':'Off');$('steer').classList.toggle('cyan',!!state.click_to_steer);
 const availableArms=Object.keys(state.arms||{});
 for(const id of ['left','right'])$(id+'-card').hidden=!availableArms.includes(id);
 $('wrists').classList.toggle('single-arm',availableArms.length===1);
 document.querySelectorAll('[data-arm]').forEach(b=>{b.hidden=b.dataset.arm==='dual'?availableArms.length<2:!availableArms.includes(b.dataset.arm);b.disabled=b.hidden;b.className=b.dataset.arm===state.active_arm?(state.active_arm==='right'?'amber':'selected'):'';b.setAttribute('aria-pressed',b.dataset.arm===state.active_arm)});document.querySelectorAll('[data-scale]').forEach(b=>{b.className=b.dataset.scale===state.step_scale?'selected':'';b.setAttribute('aria-pressed',b.dataset.scale===state.step_scale)});
 const active=state.arms?.[state.active_arm]||state.arms?.right||state.arms?.left;
 $('toggle_grip').className=state.active_arm==='left'?'cyan':'amber';
 $('armed').textContent=state.e_hold?'Hold':state.armed?'Armed':'Disarmed';$('tcp').textContent=`${(state.active_arm||'right').replace(/^./,c=>c.toUpperCase())} · ${mm(active)} mm`;
 $('head-message').textContent=!state.armed?'Monitor only':`${state.active_arm} / ${(state.last_delta_cm||[0,0,0]).map(v=>(v>=0?'+':'')+v.toFixed(1)).join(' ')} cm`;
 const joints=[];$('twin-telemetry').replaceChildren();const title=document.createElement('div');title.textContent='TCP / mm';$('twin-telemetry').append(title);
 for(const [id,a] of Object.entries(state.arms||{})){
  if($(id+'-card')){$(id+'-tau').textContent='TCP '+mm(a)+' mm';$(id+'-open').textContent='Open '+Math.round(a.gripper_open*100)+'%'}
  const line=document.createElement('div');line.style.color=colors[id];line.textContent=`${id[0].toUpperCase()} ${mm(a)}`;$('twin-telemetry').append(line);
  if($('joints').parentElement.open)a.joint_positions.forEach((v,i)=>{const el=document.createElement('div');el.className='joint';const label=document.createElement('span');label.textContent=`${id[0].toUpperCase()} J${i+1} ${(v*180/Math.PI).toFixed(1)}° / ${v.toFixed(2)}`;const meter=document.createElement('meter');meter.min=-Math.PI;meter.max=Math.PI;meter.value=v;el.append(label,meter);joints.push(el)});
 }
 if($('joints').parentElement.open)$('joints').replaceChildren(...joints);
 if(!poseEnabled)$('margin').textContent=`Margin ${Math.round(active?.margin_mm||0)} mm`;$('agent-log').textContent=(agent.action_log||[]).slice(-8).map(v=>typeof v==='string'?v:JSON.stringify(v)).join('\n');$('last-command').textContent=state.success?'Task Success ✓':state.last_command||'';
}
// CSS object-fit:contain can add letterboxing. The displayed stream can
// also be smaller than the calibrated image used by the controller.
function cameraPixel(camera,e){
 const img=cameraImage(camera),box=img.getBoundingClientRect();
 if(!img.width||!img.height||!box.width||!box.height)return null;
 const scale=Math.min(box.width/img.width,box.height/img.height);
 const w=img.width*scale,h=img.height*scale;
 const x=e.clientX-box.left-(box.width-w)/2,y=e.clientY-box.top-(box.height-h)/2;
 if(!(x>=0&&x<w&&y>=0&&y<h))return null;
 const [height,width]=state.meta?.camera_shapes?.[camera]||[img.height,img.width];
 return {u:x/w*width,v:y/h*height};
}
for(const camera of ['left_wrist','right_wrist']){
 cameraImage(camera).onclick=e=>{
  const pixel=cameraPixel(camera,e);
  if(pixel)post('click_steer',{camera,...pixel,direct:false});
 };
}
function canvasContext(canvas){const r=canvas.getBoundingClientRect(),d=devicePixelRatio||1,w=r.width,h=r.height;if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}const c=canvas.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);return {c,w,h}}
const pads={};
for(const id of ['reach_lateral','elevation_yaw']){
 const el=$(id),pad=pads[id]={x:0,y:0,hover:false,down:false,timer:null};
 const position=e=>{
  const r=el.getBoundingClientRect(),radius=Math.min(r.width,r.height)*.31;
  pad.x=(e.clientX-r.left-r.width/2)/radius;
  pad.y=-(e.clientY-r.top-r.height/2)/radius;
  const mag=Math.max(1,Math.hypot(pad.x,pad.y));
  pad.x/=mag;pad.y/=mag;
 };
 const send=async event=>{
  const stream_id=pad.stream;
  if(!stream_id||pad.busy)return;
  pad.busy=true;
  const r=await post('polar_step',{pad:id,x_norm:pad.x,y_norm:pad.y,event,stream_id});
  if(stream_id!==pad.stream)return;
  pad.busy=false;
  if(!r?.result?.ok)stop();
 };
 const stop=()=>{
  const stream_id=pad.stream;
  pad.down=false;pad.stream=null;clearInterval(pad.timer);
  if(stream_id)post('polar_step',{event:'stop',stream_id});
 };
 el.onpointerdown=e=>{
  if(pad.down)return;
  position(e);pad.down=true;pad.busy=false;
  pad.stream=id+'-'+performance.timeOrigin+'-'+performance.now();
  el.setPointerCapture(e.pointerId);
  send('start');pad.timer=setInterval(()=>send('update'),140);
 };
 el.onpointermove=e=>{position(e);pad.hover=true};
 el.onpointerleave=()=>pad.hover=false;
 for(const ev of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(ev,stop);
 window.addEventListener('blur',stop);
}
function drawPad(id){const {c,w,h}=canvasContext($(id)),cx=w/2,cy=h/2,r=Math.min(w,h)*0.30,color=colors[state.active_arm]||colors.left;c.font='8px ui-monospace';c.textAlign='center';for(const [i,f] of [.24,.58,1].entries()){c.beginPath();c.strokeStyle='rgba(255,255,255,.09)';c.setLineDash([]);c.arc(cx,cy,r*f,0,Math.PI*2);c.stroke();c.fillStyle='#a9bad0';if(i===2)c.fillText(Math.round((state.step_scale_cm||6)*10)+' mm',cx+18,cy-r*f+10)}c.setLineDash([2,4]);c.strokeStyle='rgba(255,255,255,.09)';c.beginPath();c.moveTo(cx-r,cy);c.lineTo(cx+r,cy);c.moveTo(cx,cy-r);c.lineTo(cx,cy+r);c.stroke();c.setLineDash([]);const labels=id==='reach_lateral'?['Forward','Back','Left','Right']:['Up','Down','Yaw +','Yaw −'];c.fillStyle='#c1cfdf';c.fillText(labels[0],cx,cy-r-8);c.fillText(labels[1],cx,cy+r+13);c.textAlign='right';c.fillText(labels[2],cx-r-8,cy+3);c.textAlign='left';c.fillText(labels[3],cx+r+8,cy+3);c.textAlign='center';const p=pads[id];if(p.hover||p.down){c.strokeStyle=color;c.beginPath();c.moveTo(cx,cy);c.lineTo(cx+p.x*r,cy-p.y*r);c.stroke();c.beginPath();c.arc(cx+p.x*r,cy-p.y*r,4,0,7);c.fillStyle=color;c.fill()}c.beginPath();c.arc(cx,cy,3,0,7);c.fillStyle=color;c.fill()}
let yaw=.65,pitch=.38,drag=null;
$('twin-canvas').onpointerdown=e=>{drag=[e.clientX,e.clientY];e.target.setPointerCapture(e.pointerId)};$('twin-canvas').onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(-.4,Math.min(1.2,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY]};for(const ev of ['pointerup','pointercancel','lostpointercapture'])$('twin-canvas').addEventListener(ev,()=>drag=null);
function drawTwin(){const {c,w,h}=canvasContext($('twin-canvas'));for(const [label,dx,dy,color] of [['X',23,4,'#FF453A'],['Y',-13,12,'#30D158'],['Z',0,-23,'#64D2FF']]){c.strokeStyle=color;c.fillStyle=color;c.beginPath();c.moveTo(30,h-30);c.lineTo(30+dx,h-30+dy);c.stroke();c.font='9px ui-monospace';c.fillText(label,30+dx,h-30+dy)}const now=performance.now(),links=twin.at(now),{center,extent}=twin;
 if(poseEnabled){
  const rate=twin.rate(now),label=rate?rate+' Hz · pose':'Measured pose';
  if($('margin').textContent!==label)$('margin').textContent=label;
 }
 const project=p=>{const x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2],rx=x*Math.cos(yaw)-y*Math.sin(yaw),depth=x*Math.sin(yaw)+y*Math.cos(yaw),ry=z*Math.cos(pitch)-depth*Math.sin(pitch),scale=Math.min(w*.55,h*.55)/extent/(1+(depth*Math.cos(pitch)+z*Math.sin(pitch))*.25);return [w*.5+rx*scale,h*.5-ry*scale]};const line=(a,b,color,width=1)=>{c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(...project(a));c.lineTo(...project(b));c.stroke()};for(let i=-10;i<=10;i++){line([i*.1,-1,0],[i*.1,1,0],'rgba(255,255,255,0.055)');line([-1,i*.1,0],[1,i*.1,0],'rgba(255,255,255,0.055)')}const bases=[];for(const [id,pts] of Object.entries(links)){if(!pts.length)continue;bases.push(pts[0]);const color=colors[id]||colors.left;c.shadowColor=color;c.shadowBlur=5;pts.forEach((p,i)=>{if(i)line(pts[i-1],p,color,2);c.beginPath();c.arc(...project(p),2.5,0,7);c.fillStyle='#09090b';c.fill();c.strokeStyle=color;c.stroke()});const p=pts[pts.length-1];for(const sign of [-1,1]){const q=[p[0]+.05,p[1]+sign*.035,p[2]-.035];line(p,q,color,2);line(q,[q[0],q[1],q[2]-.06],color,2)}c.shadowBlur=0}if(bases.length===2){line(bases[0],bases[1],'#b0c2d6',2);const mid=bases[0].map((v,i)=>(v+bases[1][i])/2);line([mid[0],mid[1],0],[mid[0],mid[1],mid[2]+.2],'#b0c2d6',2)}}
function animate(){drawPad('reach_lateral');drawPad('elevation_yaw');drawTwin();requestAnimationFrame(animate)}requestAnimationFrame(animate);
let keyPending=0,keyMoving=false;
async function keyMove(move,repeat){
 if(repeat && (keyPending || keyMoving || state.e_hold || !state.armed || state.dry_run))return;
 keyPending++;
 try{await post('polar_step',{pad:move[0],x_norm:move[1],y_norm:move[2]})}
 finally{keyPending--}
}
document.addEventListener('keydown',e=>{if(document.querySelector('dialog[open]'))return;if(e.key==='Escape'){e.preventDefault();document.activeElement.blur();if(!e.repeat)action('e_hold',true);return}if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||document.activeElement.isContentEditable)return;const k=e.key.toLowerCase();if(k==='/'){e.preventDefault();$('srl-input').focus();return}if(['1','2','3'].includes(k)){const arm={'1':'left','2':'right','3':'dual'}[k];if(arm==='dual'?Object.keys(state.arms||{}).length>1:state.arms?.[arm])action('set_arm',arm);return}const macros={' ':'toggle_grip',g:'grasp',v:'release',h:'ready',t:'retract'};if(macros[k]){e.preventDefault();if(!e.repeat)action(macros[k]);return}const move={w:['reach_lateral',0,1],s:['reach_lateral',0,-1],a:['reach_lateral',-1,0],d:['reach_lateral',1,0],q:['elevation_yaw',0,1],e:['elevation_yaw',0,-1]}[k];if(move){e.preventDefault();keyMove(move,e.repeat)}});
let reconnect=500;function connect(){const ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws/cockpit`);ws.onopen=()=>{reconnect=500;lastSerial=-1;state={}};ws.onmessage=e=>{try{update(JSON.parse(e.data))}catch(err){toast('Invalid cockpit update: '+err.message)}};ws.onclose=()=>{poseEnabled=false;closePose();$('status').textContent='OFFLINE';setTimeout(connect,reconnect);reconnect=Math.min(10000,reconnect*2)};ws.onerror=()=>ws.close()}
fetch('/api/state').then(r=>{if(!r.ok)throw Error('State bootstrap failed');return r.json()}).then(update).catch(e=>toast(e.message));connect();

$('engine-info').onclick=()=>$('engine-dialog').showModal();
async function copyText(text){try{await navigator.clipboard.writeText(text)}catch(e){toast('Clipboard unavailable: '+e.message)}}
$('copy-command').onclick=()=>copyText('anyrua doctor');
let evalMarkdown='',evalPolling=false;
function renderEval(data){$('eval-status').textContent=`${data.status.toUpperCase()} · ${data.error||data.progress}`;$('eval-run').disabled=data.status==='running';$('eval-stop').disabled=data.status!=='running';evalMarkdown=data.leaderboard_md||'';$('copy-markdown').disabled=!evalMarkdown;$('leaderboard').replaceChildren();for(const cell of data.summary?.cells||[]){const tr=document.createElement('tr');for(const value of [`${cell.provider} / ${cell.benchmark}`,`${(cell.success_rate*100).toFixed(0)}%`,cell.mean_turns.toFixed(2),cell.mean_clicks.toFixed(2),cell.mean_ik_residual_mm.toFixed(3)]){const td=document.createElement('td');td.textContent=value;tr.append(td)}const meter=document.createElement('progress');meter.max=1;meter.value=cell.success_rate;tr.children[1].append(meter);$('leaderboard').append(tr)}}
async function pollEval(){if(evalPolling||!$('eval-drawer').open)return;evalPolling=true;try{const r=await fetch('/api/eval/status');if(!r.ok)throw Error('Evaluation status unavailable');renderEval(await r.json())}catch(e){toast(e.message)}finally{evalPolling=false}}
$('eval-open').onclick=()=>{$('eval-provider').value=$('provider').value;$('eval-drawer').showModal();pollEval()};$('eval-close').onclick=()=>$('eval-drawer').close();
for(const id of ['eval-drawer','engine-dialog'])$(id).addEventListener('click',e=>{const r=e.target.getBoundingClientRect();if(e.target===$(id)&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))$(id).close()});
$('eval-form').onsubmit=async e=>{e.preventDefault();const benchmarks=[...document.querySelectorAll('[name="bench"]:checked')].map(e=>e.value);if(!benchmarks.length){toast('Select at least one benchmark');return}const data=await post('eval/run',{benchmarks,provider:$('eval-provider').value,backend:$('eval-backend').value,episodes:Number($('eval-episodes').value)});if(data)renderEval(data)};
$('eval-stop').onclick=async()=>{const data=await post('eval/stop',{});if(data)renderEval(data)};$('copy-markdown').onclick=()=>copyText(evalMarkdown);setInterval(pollEval,800);

let apiCatalog=[],providerInitialized=false;
const apiAliases={glm:'zhipu',dashscope:'qwen',moonshot:'kimi',claude:'anthropic',google:'gemini',codex:'chatgpt'};
function apiStatus(){const v=$('provider').value.split(':')[0];$('api-dot').classList.toggle('ready',!!apiCatalog.find(p=>p.vendor===(apiAliases[v]||v))?.configured)}
$('provider').addEventListener('input',apiStatus);
function apiSelect(){
 $('api-persist').checked=false;
 const p=apiCatalog.find(p=>p.vendor===$('api-vendor').value);
 if(!p)return;
 const [vendor,...model]=$('provider').value.split(':');
 $('api-model').value=((apiAliases[vendor]||vendor)===p.vendor&&model.join(':'))||p.default_model;
 $('api-url').value=p.custom_base_url?'':p.default_base_url;
 $('api-url').placeholder=p.custom_base_url?'Using configured URL · enter to replace':'API base URL';
 $('api-key').value='';
 $('api-result').textContent='';
}
$('api-open').onclick=async()=>{try{const r=await fetch('/api/providers');apiCatalog=(await r.json()).providers;$('api-vendor').replaceChildren(...apiCatalog.map(p=>new Option(`${p.display_name} · ${p.configured?'✓ Ready':'Key needed'}`,p.vendor)));const v=$('provider').value.split(':')[0];$('api-vendor').value=apiAliases[v]||v;if(!$('api-vendor').value)$('api-vendor').selectedIndex=0;apiSelect();$('api-dialog').showModal()}catch(e){toast(e.message)}};
$('api-vendor').onchange=apiSelect;
$('api-close').onclick=()=>$('api-dialog').close();
$('api-dialog').addEventListener('close',()=>{$('api-key').value='';$('api-persist').checked=false});
function apiData(){return {vendor:$('api-vendor').value,model:$('api-model').value,...($('api-key').value?{api_key:$('api-key').value}:{}),...($('api-url').value?{base_url:$('api-url').value}:{}),persist:$('api-persist').checked}}
$('api-test').onclick=async()=>{$('api-result').textContent='Connecting…';$('api-test').disabled=true;try{const d=apiData(),r=await post('providers/test',{...d,provider:d.vendor+':'+d.model});$('api-result').textContent=r?.ok?`✓ Connected · ${r.latency_ms} ms`:'Connection failed; see error above'}finally{$('api-test').disabled=false}};
$('api-save').onclick=async()=>{const r=await post('providers/configure',apiData());if(r){apiCatalog=r.providers;$('provider').value=r.provider;apiStatus();$('api-dialog').close()}};
$('api-clear').onclick=async()=>{const r=await post('providers/clear',{vendor:$('api-vendor').value,persist:$('api-persist').checked});if(r){apiCatalog=r.providers;apiStatus();apiSelect();$('api-result').textContent='Runtime key cleared'}};

// Natural human ↔ SkyDive interaction. All commands use the existing API.
let recognition=null,listening=false,voiceSubmit=false,launching=false,launchError=false;
let previousAgentStatus='idle',completedAt=0,lastEscape=-Infinity;
const chinese=()=>/[\u3400-\u9fff]/.test($('prompt').value);
function companionUpdate(){
 const status=agent.status||'idle';
 if(status==='done'&&previousAgentStatus!=='done')completedAt=Date.now();
 previousAgentStatus=status;
 const phase=listening?'listening':launching?'thinking':launchError?'error':status==='done'?(Date.now()-completedAt<6000?'done':'idle'):['running','thinking','error'].includes(status)?status:'idle';
 $('skydive-island').dataset.state=phase;$('skydive-island').classList.toggle('running',status==='running');
 $('run').textContent=status==='running'?'Stop':'SkyDive';
 const message=phase==='listening'?(chinese()?'正在聆听…':'Listening…'):phase==='thinking'?'SkyDive is thinking…':phase==='done'?(state.success?(chinese()?'任务完成 ✓':'Task complete ✓'):(chinese()?'本轮结束':'Run ended')):phase==='error'?(agent.error||'SkyDive needs attention'):state.last_command||'Working on your task…';
 $('skydive-bubble').hidden=phase==='idle';$('skydive-bubble').textContent=message;
}
$('run').onclick=async()=>{if(launching)return;if(agent.status==='running'){await post('agent/stop',{});return}launchError=false;launching=true;companionUpdate();try{const result=await post('agent/run',{provider:$('provider').value,prompt:$('prompt').value});if(!result){launchError=true;$('skydive-island').dataset.state='error';$('skydive-bubble').textContent='Unable to start SkyDive'}}finally{launching=false}};
$('prompt').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.isComposing){e.preventDefault();if(!e.repeat&&agent.status!=='running')$('run').click()}});
function stopVoice(submit=true){voiceSubmit=submit;if(recognition){try{submit?recognition.stop():recognition.abort()}catch(_){}}}
function startVoice(){
 if(listening)return;const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
 if(!Recognition){toast('Voice recognition is unavailable in this browser. Type your task instead.');return}
 try{recognition=new Recognition();recognition.lang=chinese()||navigator.language.startsWith('zh')?'zh-CN':'en-US';recognition.interimResults=true;recognition.continuous=false;let finalText='';voiceSubmit=true;listening=true;
 $('voice-btn').setAttribute('aria-pressed','true');companionUpdate();
 recognition.onresult=e=>{let interim='';for(let i=e.resultIndex;i<e.results.length;i++){if(e.results[i].isFinal)finalText+=e.results[i][0].transcript;else interim+=e.results[i][0].transcript}$('prompt').value=finalText+interim;promptEdited=true};
 recognition.onerror=e=>{voiceSubmit=false;toast('Voice input: '+e.error)};
 recognition.onend=()=>{listening=false;recognition=null;$('voice-btn').setAttribute('aria-pressed','false');companionUpdate();if(voiceSubmit&&finalText.trim()&&agent.status!=='running')$('run').click()};recognition.start();
 }catch(e){listening=false;recognition=null;$('voice-btn').setAttribute('aria-pressed','false');companionUpdate();toast('Voice input unavailable: '+e.message)}
}
$('voice-btn').onclick=()=>listening?stopVoice():startVoice();
document.addEventListener('keydown',e=>{
 if(e.ctrlKey&&e.code==='Space'){e.preventDefault();e.stopImmediatePropagation();if(!e.repeat)startVoice()}
 if(e.key==='Escape'){cancelHeadGesture();e.preventDefault();e.stopImmediatePropagation();for(const id of ['api-modal','api-dialog','eval-drawer','engine-dialog']){const dialog=$(id);if(dialog?.open){dialog.close();return}}stopVoice(false);if(e.repeat)return;const now=performance.now();if(now-lastEscape<=800&&agent.status==='running'){post('agent/stop',{});lastEscape=-Infinity}else{action('e_hold',true);lastEscape=now}}
},true);
document.addEventListener('keyup',e=>{if(e.code==='Space'&&listening){e.preventDefault();stopVoice()}});
window.addEventListener('blur',()=>stopVoice(false));
$('provider').addEventListener('click',()=>{const vendor=$('provider').value.split(':')[0],entry=apiCatalog.find(p=>p.vendor===(apiAliases[vendor]||vendor));if(entry&&!entry.configured&&entry.needs_key)$('api-open').click()});
setInterval(companionUpdate,150);
let headDown=null,headClickTimer=null,previousTap=null;
const headSurface=$('head-overlay');
const tapDelay=300;
function cancelHeadGesture(){
 headDown=previousTap=null;
 clearTimeout(headClickTimer);
 $('pipeline').textContent=pipelineHint();
}
$('height-mode').onclick=()=>{
 heightMode=!heightMode;
 cancelHeadGesture();
 $('height-mode').classList.toggle('selected',heightMode);
 $('height-mode').setAttribute('aria-pressed',String(heightMode));
 headSurface.setAttribute('aria-label',pipelineHint());
};
window.addEventListener('blur',cancelHeadGesture);
document.addEventListener('keydown',e=>{
 if((previousTap||headDown)&&!['Shift','Alt','Control','Meta'].includes(e.key))cancelHeadGesture();
},true);
document.addEventListener('pointerdown',e=>{
 if(e.target!==headSurface&&(previousTap||headDown))cancelHeadGesture();
},true);
headSurface.onpointerdown=e=>{
 if(e.button!==0||!e.isPrimary)return;
 const pixel=cameraPixel('head',e);
 if(!pixel){cancelHeadGesture();return}
 clearTimeout(headClickTimer);
 headDown={...pixel,x:e.clientX,y:e.clientY,id:e.pointerId,z:heightMode||e.shiftKey,fast:e.shiftKey,track:e.altKey&&!e.shiftKey&&!heightMode,arm:state.active_arm};
 headSurface.setPointerCapture(e.pointerId);
};
headSurface.onpointermove=e=>{
 if(!headDown||e.pointerId!==headDown.id||!headDown.z)return;
 const pixel=cameraPixel('head',e);
 if(!pixel)return;
 const h=state.meta?.camera_shapes?.head?.[0]||cameraImage('head').height;
 const mm=Math.max(-150,Math.min(150,(headDown.v-pixel.v)*300/h));
 $('pipeline').textContent='Z drag · '+(mm>0?'+':'')+mm.toFixed(1)+' mm';
};
headSurface.onpointerup=e=>{
 if(!headDown||e.pointerId!==headDown.id)return;
 const start=headDown,end=cameraPixel('head',e),prior=previousTap;
 cancelHeadGesture();
 if(!end||start.arm!==state.active_arm)return;
 const offset=Math.hypot(e.clientX-start.x,e.clientY-start.y);
 if(start.z&&Math.abs(e.clientY-start.y)>=2){
  const h=state.meta?.camera_shapes?.head?.[0]||cameraImage('head').height;
  const v2=Math.max(start.v-h/2,Math.min(start.v+h/2,end.v));
  post('drag_move',{camera:'head',axis:'z',u1:start.u,v1:start.v,u2:end.u,v2});
 }else if(offset>=14){
  if(!start.z)post('drag_move',{camera:'head',axis:'xy',u1:start.u,v1:start.v,u2:end.u,v2:end.v});
 }else if(start.track){
  post('click_steer',{camera:'head',...end,track:true});
 }else if(start.fast){
  post('click_steer',{camera:'head',...end});
 }else{
  const count=prior&&prior.arm===start.arm&&Math.hypot(e.clientX-prior.x,e.clientY-prior.y)<9?prior.count+1:1;
  if(count===3){action('toggle_grip');return}
  previousTap={x:e.clientX,y:e.clientY,count,arm:start.arm};
  // A second tap never moves the arm. Wait for a third or cancel the pair.
  headClickTimer=setTimeout(()=>{
   previousTap=null;
   if(count===1&&!heightMode&&start.arm===state.active_arm)post('click_steer',{camera:'head',...end});
  },tapDelay);
 }
};
headSurface.onpointercancel=cancelHeadGesture;
headSurface.onlostpointercapture=e=>{if(headDown?.id===e.pointerId)cancelHeadGesture()};
