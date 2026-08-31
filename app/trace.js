/* Animated plate: accumulates hand trajectories onto a canvas exactly as the static
   plate does — additive, density-is-brightness, dashes opening up with speed.

   Trails come from the five fingertips plus the wrist of each hand. At the playhead
   the full 21-point hand skeleton is drawn, so you see the actual articulation rather
   than a stand-in for a hand. The skeleton disappears the moment the tracker loses the
   hand: the visual is the measurement. */

const RAMP = [[0x8a,0x24,0x06],[0xd8,0x33,0x08],[0xff,0x4d,0x1c],
              [0xff,0x9c,0x66],[0xff,0xd9,0xc9]];
const BUCKETS = 8;
const JUMP_FRAC = 0.12;          // step past this fraction of the diagonal = tracker teleport
const DIAG = Math.hypot(1,1);
const PLAY_SECONDS = 12;         // 300 s of work compressed to this, in plate mode

function rampAt(v){
  const x=Math.max(0,Math.min(1,v))*(RAMP.length-1);
  const i=Math.min(RAMP.length-2,Math.floor(x)), t=x-i;
  const a=RAMP[i], b=RAMP[i+1];
  return [Math.round(a[0]+(b[0]-a[0])*t), Math.round(a[1]+(b[1]-a[1])*t),
          Math.round(a[2]+(b[2]-a[2])*t)];
}

export class Trace {
  constructor(meta, buf, gain){
    this.n=meta.frames; this.k=meta.tracks; this.dur=meta.duration_s;
    this.NL=meta.n_landmarks||21; this.nHands=(meta.hands||["left","right"]).length;
    this.bones=meta.bones||[];
    this.trailL=meta.trail_landmarks||[0,4,8,12,16,20];
    this.qOff=meta.q_off; this.qSpan=meta.q_span; this.na=meta.na??0xFFFF;
    this.gain=gain||1;
    this.raw=new Uint16Array(buf);
    this._decode();
  }
  ix(hand, lm){ return hand*this.NL+lm; }
  _decode(){
    const {n,k}=this;
    this.x=new Float32Array(n*k); this.y=new Float32Array(n*k); this.ok=new Uint8Array(n*k);
    for(let f=0;f<n;f++) for(let t=0;t<k;t++){
      const o=(f*k+t)*2, q=this.raw[o], idx=f*k+t;
      if(q===this.na) continue;
      this.ok[idx]=1;
      this.x[idx]=q/65534*this.qSpan-this.qOff;
      this.y[idx]=this.raw[o+1]/65534*this.qSpan-this.qOff;
    }
    // trail tracks: fingertips + wrist for every hand
    this.tracks=[];
    for(let h=0;h<this.nHands;h++) for(const lm of this.trailL) this.tracks.push(this.ix(h,lm));
    // per-track 95th-percentile step, excluding teleports, for the velocity ramp
    this.p95=new Map();
    for(const t of this.tracks){
      const st=[];
      for(let f=1;f<n;f++){
        const a=f*k+t, b=(f-1)*k+t;
        if(!this.ok[a]||!this.ok[b]) continue;
        const d=Math.hypot(this.x[a]-this.x[b], this.y[a]-this.y[b]);
        if(d>JUMP_FRAC*DIAG) continue;
        st.push(d);
      }
      st.sort((p,q)=>p-q);
      this.p95.set(t, st.length ? (st[Math.floor(st.length*0.95)]||1e-6) : 1e-6);
    }
    this.visible=new Uint8Array(n);
    for(let f=0;f<n;f++){
      let v=0;
      for(let h=0;h<this.nHands && !v;h++) if(this.ok[f*k+this.ix(h,0)]) v=1;
      this.visible[f]=v;
    }
  }
  draw(ctx,w,h,from,to){
    const {k}=this; to=Math.min(to,this.n); if(to<=from) return;
    const alpha=Math.max(0.05, Math.min(0.6, 0.16*Math.sqrt(this.gain)));
    const paths=Array.from({length:BUCKETS},()=>new Path2D());
    for(const t of this.tracks){
      const p95=this.p95.get(t);
      for(let f=Math.max(1,from); f<to; f++){
        const a=f*k+t, b=(f-1)*k+t;
        if(!this.ok[a]||!this.ok[b]) continue;
        const dx=this.x[a]-this.x[b], dy=this.y[a]-this.y[b];
        const step=Math.hypot(dx,dy);
        if(step>JUMP_FRAC*DIAG) continue;
        const sp=step/p95;
        if((f>>1)%2===0 && sp>0.42) continue;
        const bi=Math.min(BUCKETS-1, Math.floor(Math.max(0,Math.min(1,sp))*BUCKETS));
        paths[bi].moveTo(this.x[b]*w, this.y[b]*h);
        paths[bi].lineTo(this.x[a]*w, this.y[a]*h);
      }
    }
    ctx.globalCompositeOperation="lighter";
    for(let bi=0;bi<BUCKETS;bi++){
      const c=rampAt((bi+0.5)/BUCKETS);
      ctx.strokeStyle=`rgba(${c[0]},${c[1]},${c[2]},${(alpha*0.30).toFixed(4)})`;
      ctx.lineWidth=4.5; ctx.stroke(paths[bi]);
      ctx.strokeStyle=`rgba(${c[0]},${c[1]},${c[2]},${alpha.toFixed(4)})`;
      ctx.lineWidth=1.1; ctx.stroke(paths[bi]);
    }
  }
  /** Full 21-point skeleton at the playhead, per hand. */
  skeleton(ctx,w,h,frame,{bright=1,width=1.6}={}){
    const {k}=this; const f=Math.max(0,Math.min(this.n-1,Math.round(frame)));
    ctx.globalCompositeOperation="lighter";
    ctx.lineCap="round";
    for(let hand=0; hand<this.nHands; hand++){
      if(!this.ok[f*k+this.ix(hand,0)]) continue;          // tracker blind: draw nothing
      ctx.strokeStyle=`rgba(255,214,180,${Math.min(1,0.72*bright).toFixed(3)})`;
      ctx.lineWidth=width; ctx.beginPath();
      for(const [a,b] of this.bones){
        const ia=f*k+this.ix(hand,a), ib=f*k+this.ix(hand,b);
        if(!this.ok[ia]||!this.ok[ib]) continue;
        ctx.moveTo(this.x[ia]*w, this.y[ia]*h);
        ctx.lineTo(this.x[ib]*w, this.y[ib]*h);
      }
      ctx.stroke();
      // joints, with fingertips hotter than knuckles
      for(let lm=0; lm<this.NL; lm++){
        const i=f*k+this.ix(hand,lm); if(!this.ok[i]) continue;
        const tip=[4,8,12,16,20].includes(lm);
        ctx.fillStyle = tip ? `rgba(255,242,230,${Math.min(1,0.95*bright).toFixed(3)})`
                            : `rgba(255,150,95,${Math.min(1,0.55*bright).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(this.x[i]*w, this.y[i]*h,
                (tip?2.6:1.7)*Math.max(1, width/1.6), 0, 6.2832); ctx.fill();
      }
      // soft glow on the index tip so the eye can follow the hand
      const it=f*k+this.ix(hand,8);
      if(this.ok[it] && bright<1.3){
        const cx=this.x[it]*w, cy=this.y[it]*h, r=Math.max(9,w*0.022);
        const g=ctx.createRadialGradient(cx,cy,0,cx,cy,r);
        g.addColorStop(0,`rgba(255,232,214,${(0.55*bright).toFixed(3)})`);
        g.addColorStop(0.4,`rgba(255,120,50,${(0.22*bright).toFixed(3)})`);
        g.addColorStop(1,"rgba(255,77,28,0)");
        ctx.fillStyle=g; ctx.beginPath(); ctx.arc(cx,cy,r,0,6.2832); ctx.fill();
      }
    }
  }
}

/** Progressive player. Trail accumulates on an offscreen canvas that is never cleared;
    the skeleton is drawn on the visible canvas after compositing, so heads do not pile
    up. Playback can be driven internally (plate mode) or by a <video> (footage mode). */
export class Player {
  constructor(canvas, trace, onFrame){
    this.cv=canvas; this.tr=trace; this.onFrame=onFrame;
    this.cursor=0; this.drawn=0; this.raf=null; this.driver=null;
    // Plate mode wants bloom (density is the value). Footage mode wants the skeleton
    // legible against the real hand, so it trades bloom away.
    this.style={bloom:1.0, skeleton:1.0, skelWidth:1.6, joints:true};
    this.acc=document.createElement("canvas");
    this._resize();
    this._ro=new ResizeObserver(()=>{this._resize(); this.redraw();});
    this._ro.observe(canvas);
  }
  _resize(){
    const dpr=Math.min(2, window.devicePixelRatio||1);
    const w=this.cv.clientWidth||700, h=Math.round(w*788/1400);
    for(const c of [this.cv,this.acc]){ c.width=Math.round(w*dpr); c.height=Math.round(h*dpr); }
    this.cv.style.height=h+"px";
    this.ctx=this.cv.getContext("2d"); this.actx=this.acc.getContext("2d");
    this.dpr=dpr; this.w=w; this.h=h;
    this.actx.setTransform(dpr,0,0,dpr,0,0); this.ctx.setTransform(dpr,0,0,dpr,0,0);
  }
  clear(){
    for(const [c,x] of [[this.cv,this.ctx],[this.acc,this.actx]]){
      x.setTransform(1,0,0,1,0,0);
      x.globalCompositeOperation="source-over";
      x.clearRect(0,0,c.width,c.height);
      x.setTransform(this.dpr,0,0,this.dpr,0,0);
    }
    this.drawn=0;
  }
  _canFilter(){
    if(this.__cf===undefined){
      const c=document.createElement("canvas").getContext("2d");
      c.filter="blur(2px)"; this.__cf=c.filter!=="none"&&c.filter!=="";
    }
    return this.__cf;
  }
  _composite(frame){
    const x=this.ctx;
    x.setTransform(1,0,0,1,0,0);
    x.globalCompositeOperation="source-over"; x.filter="none";
    x.clearRect(0,0,this.cv.width,this.cv.height);
    x.globalCompositeOperation="lighter";
    const B=this.style.bloom;
    if(this._canFilter() && B>0.01){
      x.filter=`blur(${(14*this.dpr).toFixed(1)}px)`; x.globalAlpha=0.85*B; x.drawImage(this.acc,0,0);
      x.filter=`blur(${(3*this.dpr).toFixed(1)}px)`;  x.globalAlpha=0.55*B; x.drawImage(this.acc,0,0);
      x.filter="none";
    }
    x.globalAlpha=this.style.trail ?? 1; x.drawImage(this.acc,0,0);
    x.globalAlpha=1;
    x.globalCompositeOperation="source-over";
    x.setTransform(this.dpr,0,0,this.dpr,0,0);
    this.tr.skeleton(x,this.w,this.h,frame-1,
      {bright:this.style.skeleton, width:this.style.skelWidth});
  }
  seek(frame,{redraw=null}={}){
    frame=Math.max(0,Math.min(this.tr.n,Math.round(frame)));
    if(frame<this.drawn || redraw===true) this.clear();
    this.cursor=frame;
    this.tr.draw(this.actx,this.w,this.h,this.drawn,frame);
    this.drawn=Math.max(this.drawn,frame);
    this._composite(frame);
    if(this.onFrame) this.onFrame(frame,this.tr);
  }
  redraw(){ const c=this.cursor; this.clear(); this.seek(c,{redraw:true}); }
  /** Follow an external clock, e.g. a <video>'s currentTime in seconds. */
  followSeconds(getSeconds){
    this.pause();
    const step=()=>{
      const s=getSeconds();
      if(s==null){ this.driver=null; return; }
      this.seek((s/this.tr.dur)*this.tr.n);
      this.driver=requestAnimationFrame(step);
    };
    this.driver=requestAnimationFrame(step);
  }
  stopFollowing(){ if(this.driver){cancelAnimationFrame(this.driver); this.driver=null;} }
  play(){
    if(this.raf) return;
    if(this.cursor>=this.tr.n) this.seek(0,{redraw:true});
    const per=this.tr.n/(PLAY_SECONDS*1000);
    let last=performance.now();
    const step=now=>{
      const adv=(now-last)*per; last=now;
      const next=this.cursor+adv;
      if(next>=this.tr.n){ this.seek(this.tr.n); this.raf=null;
        if(this.onFrame) this.onFrame(this.tr.n,this.tr); return; }
      this.seek(next); this.raf=requestAnimationFrame(step);
    };
    this.raf=requestAnimationFrame(step);
  }
  pause(){ if(this.raf){cancelAnimationFrame(this.raf); this.raf=null;} }
  get playing(){ return !!this.raf || !!this.driver; }
  destroy(){ this.pause(); this.stopFollowing(); this._ro.disconnect(); }
}
