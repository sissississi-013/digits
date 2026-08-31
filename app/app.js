import { Trace, Player } from "./trace.js";

const TITLE = s => s.replace(/-/g," ").replace(/\b\w/g,c=>c.toUpperCase());
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

const GAUGES = [
  {k:"visible_frac", lab:"Hands visible", fmt:v=>(v*100).toFixed(1), unit:"%",
   norm:v=>v, flag:v=>v<0.6},
  {k:"tracker_per_visible_min", lab:"Trajectory breaks", fmt:v=>v.toFixed(1), unit:"/min",
   norm:v=>1-Math.min(v/25,1), flag:v=>v>12},
  {k:"body_coupling", lab:"Body-borne vibration", fmt:v=>v.toFixed(1), unit:"%",
   norm:v=>Math.min(v/28,1), flag:()=>false},
  {k:"workspace_pct", lab:"Hand workspace", fmt:v=>v.toFixed(1), unit:"% frame",
   norm:v=>Math.min(v/14,1), flag:()=>false},
  {k:"wrong_hand_rate", lab:"Not the wearer's hand", fmt:v=>(v*100).toFixed(1), unit:"%",
   norm:v=>1-Math.min(v/0.5,1), flag:v=>v>0.25},
  {k:"cycle_r", lab:"Cycle strength", fmt:v=>v.toFixed(2), unit:"r",
   norm:v=>Math.min(v/0.5,1), flag:v=>v<0.5},
];

let DATA=null, TRACEIX=null, EXPO={}, picked=[], slots=[null,null];
let sortKey="tracker_per_visible_min", sortAsc=true;

// Deep links: ?mode=plate|ghost|footage &a=<trade> &b=<trade>
// Handy for a demo, and the only way to screenshot a given state headlessly.
const Q=new URLSearchParams(location.search);
const START_MODE=["plate","ghost","footage"].includes(Q.get("mode"))?Q.get("mode"):"plate";

function ribbonSVG(r, breaks, dur){
  const n=r.length, w=1000, h=30, bw=w/n;
  let s=`<svg class="ribbon" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">`;
  for(let i=0;i<n;i++){
    const cls = r[i]>=85 ? "on" : (r[i]>=25 ? "part" : "off");
    s+=`<rect class="${cls}" x="${(i*bw).toFixed(2)}" y="0" width="${(bw+0.4).toFixed(2)}" height="${h}"/>`;
  }
  for(const t of (breaks||[])){
    const x=(t/dur)*w;
    if(x>=0&&x<=w) s+=`<line class="brk" x1="${x.toFixed(1)}" y1="0" x2="${x.toFixed(1)}" y2="9"/>`;
  }
  return s+"</svg>";
}

function gaugeHTML(clip){
  return GAUGES.map(G=>{
    const v=clip[G.k];
    if(v==null) return `<div class="g"><div><div class="g-lab">${G.lab}</div>
      <div class="g-bar"><i style="width:0"></i></div></div><div class="g-val">—</div></div>`;
    const pct=Math.max(2,Math.min(100,G.norm(v)*100));
    return `<div class="g"><div><div class="g-lab">${G.lab}</div>
      <div class="g-bar${G.flag(v)?" flag":""}"><i style="width:${pct.toFixed(1)}%"></i></div></div>
      <div class="g-val">${G.fmt(v)}<small> ${G.unit}</small></div></div>`;
  }).join("");
}

const FOOTAGE_RATE = 4;   // footage plays at this speed so 5 minutes is demoable

async function mount(el, clip, slotIx){
  if(slots[slotIx]){ slots[slotIx].destroy(); slots[slotIx]=null; }
  if(!clip){ el.innerHTML=""; return; }
  const hasTrace = TRACEIX && TRACEIX.clips[clip.clip_id];
  el.innerHTML = `
    <div class="sp-cap">
      <div class="sp-trade">${TITLE(clip.task)}</div>
      <div class="sp-id">${clip.clip_id}<br>${clip.calibrated?"calibrated":"fleet-median focal"}</div>
    </div>
    <div class="plate">
      <video class="pvid" muted playsinline preload="metadata"
             src="video/${clip.clip_id}.mp4" aria-hidden="true"></video>
      ${hasTrace ? `<canvas class="pcv"></canvas>`
                 : `<img alt="Plate for ${TITLE(clip.task)}" src="plates/${clip.clip_id}.png">`}
    </div>
    <div class="ribbon-wrap">
      <div class="ribbon-lab">
        <button class="play" type="button" aria-label="Play the plate being drawn">Replay</button>
        <span class="tread mono">0 s</span>
        <span>of ${Math.round(clip.duration_s)} s</span>
        <span class="seg" role="group" aria-label="Show the footage behind the trails">
          <button type="button" data-mode="plate" aria-pressed="true">Plate</button>
          <button type="button" data-mode="ghost" aria-pressed="false">Ghost</button>
          <button type="button" data-mode="footage" aria-pressed="false">Footage</button>
        </span>
      </div>
      <div class="scrub" role="slider" tabindex="0" aria-label="Scrub through the recording"
           aria-valuemin="0" aria-valuemax="${Math.round(clip.duration_s)}" aria-valuenow="0">
        ${ribbonSVG(clip.ribbon, clip.tracker_at, clip.duration_s)}
        <i class="playhead"></i>
      </div>
      <p class="scrub-help">Pale = a hand was tracked. Black = the tracker was blind.
        Orange ticks are breaks it could not explain by head motion. Drag to scrub.</p>
    </div>
    <div class="gauges">${gaugeHTML(clip)}</div>`;

  if(!hasTrace) return;

  // pass the whole trace index, not just the per-clip row: bones / n_landmarks /
  // trail_landmarks / hands / na all live at the top level
  const meta={...TRACEIX, ...TRACEIX.clips[clip.clip_id]};
  delete meta.clips;
  const buf=await fetch(`traces/${clip.clip_id}.bin`).then(r=>r.arrayBuffer());
  const tr=new Trace(meta, buf, EXPO[clip.clip_id]);
  const cv=el.querySelector(".pcv");
  const head=el.querySelector(".playhead");
  const read=el.querySelector(".tread");
  const btn=el.querySelector(".play");
  const scrub=el.querySelector(".scrub");

  const vid=el.querySelector(".pvid");
  const seg=el.querySelector(".seg");
  const plate=el.querySelector(".plate");
  let mode="plate", haveVideo=null;

  const pl=new Player(cv, tr, (frame)=>{
    const pct=(frame/tr.n)*100;
    head.style.left=pct.toFixed(2)+"%";
    read.textContent=`${(frame/tr.n*tr.dur).toFixed(0)} s`;
    scrub.setAttribute("aria-valuenow", (frame/tr.n*tr.dur).toFixed(0));
    btn.textContent = pl.playing ? "Pause" : "Replay";
  });
  slots[slotIx]=pl;
  pl.clear();

  // Is a proxy actually present? They are built in the background, so degrade
  // gracefully rather than offering a control that cannot work.
  const probe=new Promise(res=>{
    vid.addEventListener("loadedmetadata",()=>res(true),{once:true});
    vid.addEventListener("error",()=>res(false),{once:true});
    setTimeout(()=>res(!!vid.videoWidth),4000);
  });
  probe.then(ok=>{
    haveVideo=ok;
    if(!ok){
      seg.querySelectorAll('[data-mode="ghost"],[data-mode="footage"]').forEach(b=>{
        b.disabled=true;
        b.title="No footage proxy for this clip yet — it is still encoding";
      });
      const help=el.querySelector(".scrub-help");
      if(help) help.insertAdjacentHTML("beforeend",
        ` <b class="nofoot">Footage layer unavailable for this clip: the proxy is still
          encoding. Trades that already have one are marked in the ledger.</b>`);
    }
  });

  const setMode=async m=>{
    if(m!=="plate" && haveVideo===false) return;
    mode=m;
    seg.querySelectorAll("button").forEach(b=>
      b.setAttribute("aria-pressed", String(b.dataset.mode===m)));
    plate.dataset.mode=m;
    // plate: bloom carries the density reading. footage: the skeleton must be readable
    // against the real hand, so drop the bloom and thicken the bones.
    pl.style = m==="plate"
      ? {bloom:1.0, trail:1.0, skeleton:1.0, skelWidth:1.6}
      : m==="ghost"
        ? {bloom:0.55, trail:1.0, skeleton:1.35, skelWidth:2.0}
        : {bloom:0.10, trail:0.55, skeleton:1.6,  skelWidth:2.4};
    pl.stopFollowing(); pl.pause();
    if(m==="plate"){
      vid.pause();
      pl.seek(pl.cursor,{redraw:true});
      btn.textContent="Replay";
      return;
    }
    pl.redraw();
    vid.playbackRate=FOOTAGE_RATE;
    vid.currentTime=(pl.cursor/tr.n)*tr.dur;
    try{ await vid.play(); }catch(e){}
    pl.followSeconds(()=>vid.currentTime);
    btn.textContent="Pause";
  };
  seg.addEventListener("click",e=>{
    const b=e.target.closest("button[data-mode]");
    if(b && !b.disabled) setMode(b.dataset.mode);
  });

  const toFrame=ev=>{
    const r=scrub.getBoundingClientRect();
    return ((ev.clientX-r.left)/r.width)*tr.n;
  };
  const goto=f=>{
    pl.seek(f,{redraw:true});
    if(mode!=="plate") vid.currentTime=(pl.cursor/tr.n)*tr.dur;
  };
  let dragging=false;
  scrub.addEventListener("pointerdown",ev=>{
    dragging=true; scrub.setPointerCapture(ev.pointerId);
    pl.pause(); pl.stopFollowing(); if(mode!=="plate") vid.pause();
    goto(toFrame(ev)); btn.textContent="Replay";
  });
  scrub.addEventListener("pointermove",ev=>{
    if(!dragging) return;
    pl.seek(toFrame(ev));
    if(mode!=="plate") vid.currentTime=(pl.cursor/tr.n)*tr.dur;
  });
  scrub.addEventListener("pointerup",()=>{dragging=false;});
  scrub.addEventListener("keydown",ev=>{
    const step=tr.n/60;
    if(ev.key==="ArrowRight"){pl.pause();pl.stopFollowing();goto(pl.cursor+step);ev.preventDefault();}
    if(ev.key==="ArrowLeft"){pl.pause();pl.stopFollowing();goto(pl.cursor-step);ev.preventDefault();}
    if(ev.key==="Home"){pl.pause();pl.stopFollowing();goto(0);ev.preventDefault();}
    if(ev.key==="End"){pl.pause();pl.stopFollowing();goto(tr.n);ev.preventDefault();}
  });
  btn.addEventListener("click",async ()=>{
    if(pl.playing){
      pl.pause(); pl.stopFollowing(); if(mode!=="plate") vid.pause();
      btn.textContent="Replay"; return;
    }
    if(mode==="plate"){ pl.play(); }
    else {
      vid.playbackRate=FOOTAGE_RATE;
      if(pl.cursor>=tr.n){ pl.seek(0,{redraw:true}); vid.currentTime=0; }
      try{ await vid.play(); }catch(e){}
      pl.followSeconds(()=>vid.currentTime);
    }
    btn.textContent="Pause";
  });

  if(START_MODE!=="plate"){
    probe.then(ok=>{ if(ok) setMode(START_MODE); else if(!REDUCED) pl.play(); });
  } else if(REDUCED) pl.seek(tr.n);
  else pl.play();
}

function pickTask(task){
  const clip=DATA.clips.filter(c=>c.task===task)
    .sort((a,b)=>(b.has_video?1:0)-(a.has_video?1:0) || b.visible_frac-a.visible_frac)[0];
  if(!clip) return;
  picked=[clip, picked[0]].filter(Boolean).slice(0,2);
  render();
}

function skillCell(t){
  if(t.train_state==="scored" && t.skill!=null)
    return `${t.skill>=0?"+":""}${t.skill.toFixed(2)}`;
  if(t.train_state==="insufficient")
    return `<span title="Not enough clean windows to train on at an equal budget">too few windows</span>`;
  return "—";
}

function render(){
  document.querySelectorAll(".specimen").forEach((el,i)=>mount(el, picked[i], i));
  const tb=document.querySelector("#ledger tbody");
  const rows=[...DATA.tasks].sort((a,b)=>{
    const x=a[sortKey], y=b[sortKey];
    if(typeof x==="string") return sortAsc? x.localeCompare(y): y.localeCompare(x);
    if(x==null) return 1; if(y==null) return -1;
    return sortAsc? x-y : y-x;
  });
  const on=new Set(picked.map(c=>c&&c.task));
  tb.innerHTML=rows.map((t,i)=>`<tr tabindex="0" data-task="${t.task}"${on.has(t.task)?' data-picked=""':""}>
      <td class="t"><b>${String(i+1).padStart(2,"0")}</b>${TITLE(t.task)}</td>
      <td class="fv">${t.has_video?"&#9679;":"&#9675;"}</td>
      <td>${t.n}</td>
      <td>${t.visible_frac==null?"—":(t.visible_frac*100).toFixed(1)}</td>
      <td>${t.tracker_per_visible_min==null?"—":t.tracker_per_visible_min.toFixed(1)}</td>
      <td>${t.body_coupling==null?"—":t.body_coupling.toFixed(1)}</td>
      <td>${t.workspace_pct==null?"—":t.workspace_pct.toFixed(1)}</td>
      <td class="${t.wrong_hand_rate!=null&&t.wrong_hand_rate>0.25?"weak":""}">${t.wrong_hand_rate==null?"—":(t.wrong_hand_rate*100).toFixed(1)}</td>
      <td class="${t.cycle_r!=null&&t.cycle_r<0.5?"weak":""}">${t.cycle_r==null?"—":t.cycle_r.toFixed(2)}</td>
      <td class="skill ${t.train_state==="insufficient"?"weak":""}">${skillCell(t)}</td>
    </tr>`).join("");
  document.querySelectorAll("#ledger thead th").forEach(th=>{
    if(th.dataset.k===sortKey) th.setAttribute("aria-sort", sortAsc?"ascending":"descending");
    else th.removeAttribute("aria-sort");
  });
}

function ciRow(c, lo=-1, hi=1){
  const map=v=>((v-lo)/(hi-lo))*100;
  const pass=c.excludes_zero;
  return `<div class="vrow"${pass?' data-pass=""':''}>
    <div class="vlab">${c.label}</div>
    <div class="vci">
      <div class="axis"></div>
      <div class="band" style="left:${map(c.ci[0]).toFixed(1)}%;width:${(map(c.ci[1])-map(c.ci[0])).toFixed(1)}%"></div>
      <div class="zero"></div>
      <div class="pt" style="left:${map(c.rho).toFixed(1)}%"></div>
    </div>
    <div class="vnum">${c.rho>=0?"+":""}${c.rho.toFixed(2)}<s>${pass?"passes":"crosses 0"}</s></div>
  </div>`;
}

function renderValidity(v){
  const host=document.getElementById("valbody");
  if(!host) return;
  if(!v){ host.innerHTML=`<p class="mono">Validation has not been run yet.</p>`; return; }
  const card=(title,q,rows)=>`<div class="valcard"><h3>${title}</h3><p class="q">${q}</p>
    ${rows.map(r=>ciRow(r)).join("")}
    <div class="vscale"><span>-1</span><span>0</span><span>+1</span></div></div>`;
  host.innerHTML =
    card("Predicting whether a trade trains at all",
         `Of ${v.n_scored+v.n_insufficient} trades measured, ${v.n_insufficient} could not yield
          enough clean windows to train on at an equal budget. Which cheap metric saw that coming?`,
         v.correlations_gate || []) +
    card("Predicting how well it trains",
         `Among the ${v.n_scored} trades that do train, forecast skill spans
          ${v.skill_min>=0?"+":""}${(v.skill_min??0).toFixed(2)} to
          ${v.skill_max>=0?"+":""}${(v.skill_max??0).toFixed(2)} over a constant-velocity baseline.`,
         v.correlations || []) +
    `<p class="valfoot" style="grid-column:1/-1">
      Forecast skill is a stable property of the trade, not training noise: between-trade spread is
      ${(v.between_spread??0).toFixed(3)} against a mean within-trade standard deviation of
      ${(v.seed_sd_mean??0).toFixed(3)} across ${v.n_seeds||"several"} seeds
      (${((v.between_spread||0)/Math.max(v.seed_sd_mean||1e-9,1e-9)).toFixed(0)}x).
      Intervals are 2.5-97.5 percentile over 10,000 bootstrap resamples of the trades.
      A metric whose interval crosses zero is reported, not removed &mdash; including
      <b>trajectory breaks</b>, the metric this project is technically proudest of.
     </p>`;
}

Promise.all([
  fetch("data/metrics.json").then(r=>r.json()),
  fetch("data/traces.json").then(r=>r.json()).catch(()=>null),
  fetch("data/exposure.json").then(r=>r.json()).catch(()=>({})),
  fetch("data/validity.json").then(r=>r.json()).catch(()=>null),
  fetch("data/video_index.json").then(r=>r.json()).catch(()=>[]),
]).then(([d,tix,ex,val,vids])=>{
  const vset=new Set(vids||[]);
  for(const t of d.tasks)
    t.has_video = d.clips.some(c=>c.task===t.task && vset.has(c.clip_id));
  for(const c of d.clips) c.has_video = vset.has(c.clip_id);
  DATA=d; TRACEIX=tix; EXPO=ex||{};
  renderValidity(val);
  const totS=d.clips.reduce((s,c)=>s+c.duration_s,0);
  document.getElementById("f-release").textContent="WORLD_CONTEXT_HACKATHON_V3_PUBLIC 3.1.1";
  document.getElementById("f-trades").textContent=`${d.tasks.length} measured of 50 in release`;
  document.getElementById("f-plates").textContent=`${d.clips.length}`;
  document.getElementById("f-sampled").textContent=`${(totS/60).toFixed(0)} min at 10 Hz`;

  const withTrace=t=>d.clips.some(c=>c.task===t.task && TRACEIX && TRACEIX.clips[c.clip_id]);
  const cand=[...d.tasks].filter(t=>t.tracker_per_visible_min!=null && withTrace(t))
    .sort((a,b)=>a.tracker_per_visible_min-b.tracker_per_visible_min);
  const pickClip=t=>d.clips.filter(c=>c.task===t.task).sort((a,b)=>b.visible_frac-a.visible_frac)[0];
  const byName=n=>d.clips.filter(c=>c.task===n).sort((a,b)=>b.visible_frac-a.visible_frac)[0];
  const qa=Q.get("a")&&byName(Q.get("a")), qb=Q.get("b")&&byName(Q.get("b"));
  if(qa||qb) picked=[qa,qb].filter(Boolean);
  else picked=cand.length>1 ? [pickClip(cand[0]), pickClip(cand[cand.length-1])] : [pickClip(cand[0])];
  render();

  const tb=document.querySelector("#ledger tbody");
  tb.addEventListener("click",e=>{const tr=e.target.closest("tr"); if(tr) pickTask(tr.dataset.task);});
  tb.addEventListener("keydown",e=>{
    if(e.key==="Enter"||e.key===" "){const tr=e.target.closest("tr");
      if(tr){e.preventDefault(); pickTask(tr.dataset.task);}}
  });
  document.querySelector("#ledger thead").addEventListener("click",e=>{
    const th=e.target.closest("th"); if(!th) return;
    if(sortKey===th.dataset.k) sortAsc=!sortAsc; else {sortKey=th.dataset.k; sortAsc=true;}
    render();
  });
}).catch(e=>{
  document.querySelector("main").insertAdjacentHTML("afterbegin",
    `<p class="mono" style="color:var(--oxide);padding:20px 0">Could not load data —
     serve this folder over HTTP rather than opening the file directly. ${e}</p>`);
});
