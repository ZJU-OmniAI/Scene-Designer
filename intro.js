/* Cinematic opening; all assets are local and the research page stays unchanged. */
(()=>{
 'use strict';
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const replay=document.createElement('button');replay.className='intro-replay';replay.type='button';replay.setAttribute('aria-label','Replay opening animation');
 replay.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M5 8a8 8 0 1 1-1 8M5 3v5h5"/><path d="m10 9 5 3-5 3z"/></svg><span>Replay intro</span>';
 document.querySelector('.resources').append(replay);
 let finishCurrent=null,sceneModule;
 const clamp=t=>Math.max(0,Math.min(1,t));
 const smooth=t=>{t=clamp(t);return t*t*(3-2*t);};
 // Preserve the 4.6 s total: compose 1.35 s, deconstruct .70 s, discover 2.55 s.
 // Remap every visual effect together so particles, camera and page reveal stay synchronized.
 const sceneTime=t=>t<=1.35?t:t<=2.05?1.35+(t-1.35)*1.2/.7:2.55+(t-2.05)*2.05/2.55;
 async function start(){
  if(finishCurrent||reduced.matches)return;
  const previous=document.activeElement,overlay=document.createElement('div');
  overlay.className='room-intro cinematic-intro';overlay.setAttribute('role','dialog');overlay.setAttribute('aria-modal','true');overlay.setAttribute('aria-label','Illustrative three-dimensional room opening');
  overlay.innerHTML='<div class="cinema-halo" aria-hidden="true"></div><canvas aria-hidden="true"></canvas><div class="intro-wordmark" aria-hidden="true"><span class="cinema-eyebrow">ZJU · OMNIAI</span>Scene-Designer<span>.</span></div><div class="cinema-phase" aria-hidden="true"><span class="cinema-phase-number">01</span><span class="cinema-phase-label">COMPOSE</span><i></i></div><div class="intro-caption" aria-hidden="true"><span>DESIGN / DECONSTRUCT / DISCOVER</span></div><button class="intro-skip" type="button">Skip intro <span aria-hidden="true">↗</span></button><div class="intro-timeline" aria-hidden="true"><i></i></div>';
  document.body.append(overlay);document.body.classList.add('intro-active','intro-arrived');
  window.scrollTo({top:0,behavior:'instant'});
  const blocked=[...document.body.children].filter(el=>el!==overlay&&el instanceof HTMLElement&&!['SCRIPT','STYLE'].includes(el.tagName));
  const inertStates=blocked.map(el=>el.inert);blocked.forEach(el=>el.inert=true);
  const canvas=overlay.querySelector('canvas');
  const skip=overlay.querySelector('button');skip.focus({preventScroll:true});
  let engine=null,frame=0,done=false,phase=-1,last=0,elapsed=0,drawFrame=null,timeout=0;
  const bar=overlay.querySelector('.intro-timeline i'),number=overlay.querySelector('.cinema-phase-number'),label=overlay.querySelector('.cinema-phase-label');
  function size(){engine?.resize(innerWidth,innerHeight);}
  function finish(){
   if(done)return;done=true;cancelAnimationFrame(frame);clearTimeout(timeout);removeEventListener('resize',size);document.removeEventListener('keydown',keys);document.removeEventListener('visibilitychange',visibility);
   canvas.removeEventListener('webglcontextlost',contextLost);engine?.dispose();blocked.forEach((el,i)=>el.inert=inertStates[i]);overlay.remove();document.body.classList.remove('intro-active');finishCurrent=null;
   if(previous instanceof HTMLElement&&previous!==document.body)previous.focus({preventScroll:true});else document.querySelector('.wordmark')?.focus({preventScroll:true});
  }
  function keys(event){if(event.key==='Escape'){event.preventDefault();finish();}if(event.key==='Tab'){event.preventDefault();skip.focus();}}
  function visibility(){
   cancelAnimationFrame(frame);last=0;
   if(!document.hidden&&drawFrame&&!done)frame=requestAnimationFrame(drawFrame);
  }
  function contextLost(event){event.preventDefault();finish();}
  // A tab opened in the background must not consume or cancel the opening.
  function loadingWatchdog(){
   if(document.hidden){timeout=setTimeout(loadingWatchdog,1000);return;}
   finish();
  }
  timeout=setTimeout(loadingWatchdog,30000);finishCurrent=finish;
  canvas.addEventListener('webglcontextlost',contextLost);
  skip.addEventListener('click',finish);document.addEventListener('keydown',keys);document.addEventListener('visibilitychange',visibility);addEventListener('resize',size);
  try{
   sceneModule??=import('./intro-scene.js');const {createIntroScene}=await sceneModule;if(done)return;
   engine=createIntroScene(overlay.querySelector('canvas'));size();engine.render(0);if(done){engine.dispose();return;}
   overlay.classList.add('cinema-ready');clearTimeout(timeout);
   function draw(now){
    if(done||document.hidden)return;
    // Count visible playback, not time spent loading, compiling, or in another tab.
    if(!last)last=now;
    const delta=now-last;
    const t=elapsed;if(t>=4.6){finish();return;}
    // Avoid unbounded rendering on high-refresh monitors.
    if(delta>=1000/60-1){
     elapsed+=Math.min(delta,80)/1000;last=now;const playhead=sceneTime(t);engine.render(playhead*1.9);
     const current=t<1.35?0:t<2.05?1:2;
     if(current!==phase){phase=current;number.textContent=['01','02','03'][phase];label.textContent=['COMPOSE','DECONSTRUCT','DISCOVER'][phase];overlay.dataset.phase=String(phase);}
     bar.style.transform=`scaleX(${clamp(t/4.6)})`;
     // Reveal the real homepage underneath while geometry and embers still cross it.
     const reveal=smooth((playhead-2.35)/1.55);
     overlay.style.setProperty('--reveal-radius',`${reveal*Math.hypot(innerWidth,innerHeight)*.8}px`);
     overlay.style.setProperty('--backdrop-opacity',1-smooth((playhead-3.15)/.9));
     overlay.style.setProperty('--chrome-opacity',1-smooth((playhead-2.1)/.65));
     canvas.style.opacity=1-smooth((playhead-3.65)/.95);
    }
    frame=requestAnimationFrame(draw);
   }
   drawFrame=draw;if(!document.hidden)frame=requestAnimationFrame(draw);
  }catch(error){console.warn('Opening unavailable; showing the project page.',error);finish();}
 }
 replay.addEventListener('click',start);replay.hidden=reduced.matches;
 reduced.addEventListener('change',()=>{replay.hidden=reduced.matches;if(reduced.matches)finishCurrent?.();});
 // Every fresh homepage entry plays; explicit section/video links keep their destination.
 if(!location.hash&&!reduced.matches)start();
})();
