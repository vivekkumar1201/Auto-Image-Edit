const $ = id => document.getElementById(id);
const canvas = document.querySelector("canvas"), ctx = canvas.getContext("2d");
const stages = {
  source:["Source photo","Input","Drag from the object to where its base should rest, or tap the object then its destination."],
  mask:["Object mask","MobileSAM","White pixels belong to the selected object."],
  cutout:["Object cutout","RGBA","Transparent cutout at the original resolution of the working image."],
  depth:["Scene depth","Depth Anything V2","Bright colors are nearer. The downloadable array contains estimated meters."],
  plate:["Clean plate","Big-LaMa","The source mask was expanded around the object boundary before inpainting."],
  placement:["Projection","Object scale","The arrow connects the contact points. Green shows the projected footprint."],
  visibility:["Visibility","Depth comparison","Green is visible object area. Coral is hidden behind nearer scene pixels."],
  shadow:["Contact shadow","Approximation","White intensity indicates darkening beneath the object. Black means no shadow."],
  final:["Final composite","Output","Select Place base to try another destination."]
};
let run, artifacts={}, box, target, active="source", mode="auto", drag, prepared=false, busy=false, version=0;
let objectPoint=null, reference=null;
const placeOutputs=["placement","visibility","shadow","final"];
async function api(url, options){
  const response=await fetch(url,options);
  const data=await response.json();
  if(!response.ok) throw Object.assign(Error(data.error || response.statusText),{needsReference:data.needsReference});
  return data;
}
function controls(){
  $("process").disabled=busy || !run || !(box || objectPoint) || !target;
  $("process").textContent=prepared?"Update placement":"Process photo";
  for(const name of ["auto","select","place","scene","rule","refine","upload","sample","shadow"]) $(name).disabled=busy;
}
function cards(){
  $("stages").replaceChildren();
  for(const [key,[label,model]] of Object.entries(stages)){
    const b=document.createElement("button"), item=artifacts[key];
    b.className="stage"; b.disabled=!item; b.setAttribute("aria-pressed",active===key);
    const thumb=item?document.createElement("img"):document.createElement("span");
    if(item){thumb.src=item.url;thumb.alt="";}else{thumb.className="empty";thumb.textContent="·";}
    const text=document.createElement("strong"); text.textContent=label;
    const small=document.createElement("small");small.textContent=model;
    b.append(thumb,text,small);b.onclick=()=>show(key);$("stages").append(b);
  }
}
function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!artifacts[active]) return;
  ctx.drawImage(artifacts[active].img,0,0);
  if(active!=="source") return;
  if(mode==="refine" && artifacts.cutout){
    ctx.fillStyle="rgba(6,10,8,.58)";
    ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(artifacts.cutout.img,0,0);
  }
  ctx.lineWidth=Math.max(2,canvas.width/220);ctx.strokeStyle="#c5f193";
  if(objectPoint){ctx.beginPath();ctx.arc(...objectPoint,6,0,2*Math.PI);ctx.stroke();}
  if(box) ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);
  if(target){const [x,y]=target;ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.stroke();
    ctx.beginPath();ctx.moveTo(x-12,y);ctx.lineTo(x+12,y);ctx.moveTo(x,y-12);ctx.lineTo(x,y+12);ctx.stroke();}
}
function show(key){
  if(!artifacts[key])return;
  active=key;$("title").textContent=stages[key][0];$("caption").textContent=stages[key][2];
  $("download").hidden=false;$("download").href=artifacts[key].url;$("download").download=key+".png";
  cards();draw();
}
function geometryReset(){
  $("trajectory").hidden=true;
  $("motionFile").removeAttribute("href");
  for(const key of placeOutputs)delete artifacts[key];
  for(const id of ["sourceZ","targetZ","scale"])$(id).textContent="—";
}
function invalidate(){
  $("review").hidden=true;prepared=false;geometryReset();
  for(const key of ["mask","cutout","plate","depth"])delete artifacts[key];
  $("raw").hidden=true;show("source");controls();
}
async function loadArtifact(key){
  const url="/api/runs/"+run+"/files/"+key+"?v="+(++version);
  const img=new Image();img.src=url;await img.decode();artifacts[key]={url,img};
}
async function loadPhoto(blob,sample){
  $("review").hidden=true;busy=true;controls();run=null;box=target=objectPoint=reference=null;prepared=false;artifacts={};geometryReset();
  $("download").hidden=$("raw").hidden=true;$("status").textContent="Preparing photo…";cards();draw();
  try{
    const form=new FormData();form.set("image",blob,"photo");
    const data=await api("/api/runs",{method:"POST",body:form});run=data.id;
    canvas.width=data.width;canvas.height=data.height;$("size").textContent=data.width+" × "+data.height+" px";
    if(sample){box=[206,151,418,396];target=[156,443];$("scene").value="outdoor";}
    await loadArtifact("source");setMode("auto");
    $("status").textContent=sample?"Sample selection ready. Process or adjust the box.":"Drag from the object to the destination and release to edit.";
  }catch(e){$("status").textContent=e.message;}
  finally{busy=false;controls();}
}
function setMode(next){
  mode=next;for(const id of ["auto","select","place"])$(id).setAttribute("aria-pressed",id===next);
  show("source");
  if(next==="refine")$("caption").textContent="The current selection is highlighted. Drag a box around the whole object to repeat the edit at the same destination.";
  if(next==="select")$("caption").textContent="Drag a box around the object, then choose its destination.";
  if(next==="place")$("caption").textContent="Tap where the object’s base should rest.";
  if(next==="reference")$("caption").textContent="Tap a nearby visible patch of the intended surface. The drop point stays fixed.";
}
let previewPending=false;
async function previewDrag(){
  if(previewPending || !prepared || !drag || mode!=="place")return;
  previewPending=true;
  const requested=target, rule=$("rule").value;
  const current=()=>drag && !busy && prepared && mode==="place" && active==="source" && target===requested && $("rule").value===rule;
  try{
    const data=await api("/api/runs/"+run+"/preview",{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify({target:requested,reference,rule})});
    if(current()){
      ctx.drawImage(artifacts.plate.img,0,0);
      const s=data.scale;
      ctx.drawImage(artifacts.cutout.img,target[0]-s*data.source[0],target[1]-s*data.source[1],
        canvas.width*s,canvas.height*s);
      $("scale").textContent=s.toFixed(3)+"×";
    }
  }catch(error){if(current())$("status").textContent=error.message;}
  finally{previewPending=false;if(drag && target!==requested)requestAnimationFrame(previewDrag);}
}
function location(e){
  const r=canvas.getBoundingClientRect();
  return [Math.min(canvas.width-1,Math.max(0,Math.floor((e.clientX-r.left)*canvas.width/r.width))),
    Math.min(canvas.height-1,Math.max(0,Math.floor((e.clientY-r.top)*canvas.height/r.height)))];
}
canvas.onpointerdown=e=>{
  if(busy || active!=="source" || !run)return;
  canvas.setPointerCapture(e.pointerId);drag=location(e);
  if(mode==="auto"){
    objectPoint=drag;box=null;target=reference=null;invalidate();draw();
  }else if(mode==="place"){reference=null;target=drag;geometryReset();draw();cards();}
};
canvas.onpointermove=e=>{
  if(!drag || busy)return;
  const p=location(e);
  if(mode==="select" || mode==="refine")box=[Math.min(p[0],drag[0]),Math.min(p[1],drag[1]),Math.max(p[0],drag[0]),Math.max(p[1],drag[1])];
  else if(mode!=="reference")target=p;
  draw();
  if(mode==="place")previewDrag();
};
canvas.onpointerup=e=>{
  if(!drag)return;
  canvas.onpointermove(e);
  const release=location(e);
  drag=null;
  if(mode==="reference"){
    reference=release;processRun();return;
  }
  if(mode==="auto"){
    if(Math.hypot(release[0]-objectPoint[0],release[1]-objectPoint[1])<4){
      target=null;setMode("place");$("status").textContent="Tap where the object's base should rest.";
    }else{target=release;processRun();}
    controls();return;
  }
  if(mode==="refine"){
    if(!box || box[2]-box[0]<3 || box[3]-box[1]<3){
      box=null;draw();$("status").textContent="Draw a larger box around the whole object.";return;
    }
    objectPoint=reference=null;
    invalidate();setMode("place");processRun();return;
  }
  if(mode==="select"){
    reference=objectPoint=target=null;invalidate();
    if(!box || box[2]-box[0]<3 || box[3]-box[1]<3){box=null;$("status").textContent="Drag a larger selection."; }
    else{setMode("place");$("status").textContent="Click the surface where the object's base should rest.";}
  }else if(prepared || objectPoint){processRun();}
  controls();
};
canvas.onpointercancel=()=>{
  drag=null;
  if(mode==="refine"){box=null;draw();return;}
  invalidate();
};
$("refine").onclick=()=>{
  if(busy || !prepared || !target || !objectPoint)return;
  setMode("refine");
  $("status").textContent="Draw around the original object. The destination stays fixed.";
};
for(const id of ["auto","select","place"])$(id).onclick=()=>setMode(id);
$("scene").onchange=invalidate;
$("rule").onchange=()=>{
  reference=null;
  if(mode==="reference")setMode("place");
  if(prepared)processRun();
};
$("shadow").onchange=()=>{if(prepared)processRun();};
$("upload").onchange=e=>{const file=e.target.files[0];if(file)loadPhoto(file,false);e.target.value="";};
async function sample(){try{const res=await fetch("/assets/sample.jpg");if(!res.ok)throw Error("Sample unavailable");await loadPhoto(await res.blob(),true);}catch(e){$("status").textContent=e.message;}}
$("sample").onclick=sample;
async function block(stage,body,label){
  $("status").textContent=label+"…";
  const data=await api("/api/runs/"+run+"/"+stage,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  await Promise.all(data.outputs.map(loadArtifact));
  show(data.outputs.at(-1));
  return data;
}
async function processRun(){
  if(busy || !(objectPoint || box) || !target)return;
  busy=true;controls();
  try{
    if(!prepared){
      const selection=await block("mask",objectPoint ? {point:objectPoint} : {box},"Extracting with MobileSAM");
      await block("depth",{scene:$("scene").value},"Estimating metric depth");
      $("raw").href="/api/runs/"+run+"/files/meters";$("raw").hidden=false;
      await block("plate",{},"Filling source with Big-LaMa");
      prepared=true;
      $("review").hidden=!objectPoint;
      $("reviewHint").textContent=selection.suggestBox
        ? "MobileSAM gave this selection a low score. Check the outline for missing parts or extra background."
        : "If the outline misses part of the object, redraw it without moving the destination.";
    }
    geometryReset();
    const data=await block("place",{target,reference,rule:$("rule").value,shadow:$("shadow").checked},"Compositing");
    if(data.motion){
      const dz=data.motion.axialFraction;
      $("travel").textContent=Math.abs(dz)<0.0005?"No axial movement":
        (100*Math.abs(dz)).toFixed(1)+"% "+(dz<0?"toward the camera":"away from the camera");
      $("trajectory").hidden=false;
      $("motionFile").href="data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(data,null,2));
    }
    $("sourceZ").textContent=data.sourceDepth.toFixed(2)+" m";$("targetZ").textContent=data.targetDepth.toFixed(2)+" m";
    $("scale").textContent=data.scale.toFixed(3)+"×";$("status").textContent="Complete. "+data.support+". Select an output below to inspect or download.";
  }catch(e){$("status").textContent=e.message;if(prepared)setMode(e.needsReference?"reference":"place");}
  finally{busy=false;controls();cards();}
}
$("process").onclick=processRun;
sample();
