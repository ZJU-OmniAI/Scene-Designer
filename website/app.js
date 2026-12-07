'use strict';
const $ = (s, root=document) => root.querySelector(s);
let toastTimer;
function toast(message){const el=$('#toast');el.textContent=message;el.classList.add('visible');clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove('visible'),3300);}
async function copyText(text){try{await navigator.clipboard.writeText(text);}catch{const field=document.createElement('textarea');field.value=text;field.style.position='fixed';field.style.opacity='0';document.body.append(field);field.select();const ok=document.execCommand('copy');field.remove();if(!ok)throw new Error('Copy unavailable');}}
$('#github-button')?.addEventListener('click',()=>toast('The GitHub repository link will be added here when available.'));
$('#copy-citation').addEventListener('click',async()=>{try{await copyText($('#citation-code').textContent);toast('BibTeX citation copied');confirmCopy($('#copy-citation'));}catch{toast('Please select the citation text to copy it.');}});
document.querySelectorAll('.copy-prompt').forEach(button=>button.addEventListener('click',async()=>{try{await copyText($('blockquote',button.closest('.demo-row')).textContent);toast('Prompt copied');confirmCopy(button);}catch{toast('Please select the prompt text to copy it.');}}));
const demos=[...document.querySelectorAll('.demo-row')];
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{document.querySelectorAll('[data-filter]').forEach(b=>{const active=b===button;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});let count=0;demos.forEach(row=>{const show=button.dataset.filter==='all'||row.dataset.category===button.dataset.filter;row.hidden=!show;if(show)count++;else $('video',row).pause();});$('#demo-count').textContent=count+(count===1?' scene':' scenes');}));
const demoObserver=new IntersectionObserver(entries=>entries.forEach(({target,isIntersecting})=>{if(isIntersecting&&!target.src){target.src=target.dataset.src;target.preload='metadata';target.load();}else if(!isIntersecting){target.pause();if(target.getAttribute('src')){target.removeAttribute('src');target.load();}}}),{rootMargin:'300px 0px'});
document.querySelectorAll('.demo-media video').forEach(video=>{video.style.backgroundImage=`url("${video.poster}")`;demoObserver.observe(video);video.addEventListener('play',()=>{document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause();});});video.addEventListener('error',()=>{const link=$('.video-fallback',video.closest('.demo-media'));link.textContent='Open video in a new tab ↗';});});
const overviewVideo=$('#overview-video');
overviewVideo.addEventListener('play',()=>document.querySelectorAll('.demo-media video').forEach(v=>v.pause()));
new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)overviewVideo.pause();},{threshold:0}).observe(overviewVideo);
const sections=['overview','motivation','method','evaluation','demo','citation'];const navLinks=[...document.querySelectorAll('.site-header nav a')];
let navFrame=false;
function updateNavigation(){let active='';sections.forEach(id=>{const rect=document.getElementById(id).getBoundingClientRect();if(rect.top<=160&&rect.bottom>160)active=id;});if(scrollY+innerHeight>=document.documentElement.scrollHeight-3)active='citation';navLinks.forEach(a=>{const on=a.hash==='#'+active;a.classList.toggle('active',on);if(on)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');});navFrame=false;}
addEventListener('scroll',()=>{if(!navFrame){navFrame=true;requestAnimationFrame(updateNavigation);}}, {passive:true});
updateNavigation();

// Paper figures retain a direct link when scripting is unavailable.
const figureDialog=$('#figure-dialog'),figureFull=$('#figure-full');let figureScale=100;
function updateFigureScale(){figureFull.style.width=figureScale+'%';$('#figure-scale').value=figureScale+'%';$('#figure-less').disabled=figureScale<=100;$('#figure-more').disabled=figureScale>=300;}
const motionPreference=matchMedia('(prefers-reduced-motion: reduce)'),finePointer=matchMedia('(hover: hover) and (pointer: fine)');
document.querySelectorAll('.figure-zoom').forEach(link=>{
 link.addEventListener('click',event=>{if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;event.preventDefault();figureFull.src=link.href;figureFull.alt=$('img',link).alt;$('#figure-dialog-title').textContent=link.dataset.figureTitle;$('#figure-original').href=link.href;figureScale=100;updateFigureScale();figureDialog.showModal();document.body.classList.add('figure-is-open');$('.figure-viewport').scrollTo(0,0);});

});
$('#figure-more').addEventListener('click',()=>{figureScale=Math.min(300,figureScale+50);updateFigureScale();});
$('#figure-less').addEventListener('click',()=>{figureScale=Math.max(100,figureScale-50);updateFigureScale();});
$('#figure-close').addEventListener('click',()=>figureDialog.close());
figureDialog.addEventListener('click',event=>{if(event.target!==figureDialog)return;const r=figureDialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)figureDialog.close();});
figureDialog.addEventListener('close',()=>document.body.classList.remove('figure-is-open'));

// Keep all content readable without JavaScript; enhancements follow user motion preferences.
const copyTimers=new WeakMap();
function confirmCopy(button){
 const icon=button.querySelector('.copy-icon');if(!icon)return;
 if(!icon.dataset.original)icon.dataset.original=icon.innerHTML;
 clearTimeout(copyTimers.get(button));
 icon.innerHTML='<path d="m5 12 4 4L19 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>';
 button.classList.remove('copy-confirmed');void icon.getBoundingClientRect();button.classList.add('copy-confirmed');
 copyTimers.set(button,setTimeout(()=>{icon.innerHTML=icon.dataset.original;button.classList.remove('copy-confirmed');},1800));
}
const navigation=$('.site-header nav'),header=$('.site-header');
const indicator=document.createElement('span');indicator.className='nav-indicator';indicator.setAttribute('aria-hidden','true');navigation.append(indicator);
const progress=document.createElement('span');progress.className='reading-progress';progress.setAttribute('aria-hidden','true');header.append(progress);
let leftEdge=0,rightEdge=0,leftVelocity=0,rightVelocity=0,targetLeft=0,targetRight=0,indicatorFrame=0,lastTick=0,indicatorReady=false;
function paintIndicator(){indicator.style.transform=`translateX(${leftEdge}px)`;indicator.style.width=Math.max(0,rightEdge-leftEdge)+'px';}
function animateIndicator(now){
 const dt=Math.min((now-(lastTick||now-16))/1000,.032);lastTick=now;
 const movingRight=(targetLeft+targetRight)>(leftEdge+rightEdge);
 const kl=movingRight?210:380,kr=movingRight?380:210;
 leftVelocity+=((targetLeft-leftEdge)*kl-leftVelocity*28)*dt;
 rightVelocity+=((targetRight-rightEdge)*kr-rightVelocity*28)*dt;
 leftEdge+=leftVelocity*dt;rightEdge+=rightVelocity*dt;paintIndicator();
 if(Math.abs(targetLeft-leftEdge)+Math.abs(targetRight-rightEdge)+Math.abs(leftVelocity)+Math.abs(rightVelocity)>.12){indicatorFrame=requestAnimationFrame(animateIndicator);}else{leftEdge=targetLeft;rightEdge=targetRight;paintIndicator();indicatorFrame=0;lastTick=0;}
}
function syncIndicator(){
 const active=navigation.querySelector('a.active');
 if(!active){indicator.style.opacity='0';return;}
 const r=active.getBoundingClientRect(),nr=navigation.getBoundingClientRect();
 targetLeft=r.left-nr.left+navigation.scrollLeft;targetRight=targetLeft+r.width;indicator.style.opacity='1';
 if(!indicatorReady||motionPreference.matches){cancelAnimationFrame(indicatorFrame);indicatorFrame=0;leftEdge=targetLeft;rightEdge=targetRight;leftVelocity=rightVelocity=0;paintIndicator();indicatorReady=true;}
 else if(!indicatorFrame)indicatorFrame=requestAnimationFrame(animateIndicator);
}
function syncNavigationSurface(){
 const remaining=Math.max(0,navigation.scrollWidth-navigation.clientWidth-navigation.scrollLeft);
 navigation.style.setProperty('--fade-left',Math.min(22,Math.max(0,navigation.scrollLeft))+'px');
 navigation.style.setProperty('--fade-right',Math.min(22,remaining)+'px');
 header.classList.toggle('is-scrolled',scrollY>20);
 const range=document.documentElement.scrollHeight-innerHeight;
 progress.style.transform=`scaleX(${range>0?Math.min(1,Math.max(0,scrollY/range)):0})`;
}
new MutationObserver(()=>{syncIndicator();syncNavigationSurface();}).observe(navigation,{subtree:true,attributes:true,attributeFilter:['class']});
navigation.addEventListener('scroll',syncNavigationSurface,{passive:true});
let surfaceFrame=0;addEventListener('scroll',()=>{if(!surfaceFrame)surfaceFrame=requestAnimationFrame(()=>{syncNavigationSurface();surfaceFrame=0;});},{passive:true});
new ResizeObserver(()=>{syncIndicator();syncNavigationSurface();}).observe(navigation);
document.fonts.ready.then(()=>{syncIndicator();syncNavigationSurface();});
navLinks.forEach(link=>link.addEventListener('click',()=>{if(navigation.scrollWidth>navigation.clientWidth){navigation.scrollTo({left:Math.max(0,link.offsetLeft-(navigation.clientWidth-link.offsetWidth)/2),behavior:motionPreference.matches?'instant':'smooth'});}}));

const revealTargets=document.querySelectorAll('.section-intro,.method-top,.pipeline-step,.reward-pair article,.challenge,.method-detail,.evaluation-part,.demo-heading,.demo-row,.citation-grid');
const revealObserver=new IntersectionObserver(entries=>entries.forEach(({target,isIntersecting})=>{if(isIntersecting){target.classList.add('is-visible');revealObserver.unobserve(target);}}),{threshold:0,rootMargin:'0px 0px -35px 0px'});
if(!motionPreference.matches){
 document.querySelectorAll('.hero-kicker,.hero-brand,.paper-title,.opening-quote,.authors,.affiliations,.equal-contribution,.resources').forEach((el,i)=>{el.style.setProperty('--entry-delay',Math.min(i*65,325)+'ms');el.classList.add('hero-enter');});
 revealTargets.forEach(el=>{if(el.getBoundingClientRect().top>innerHeight){el.classList.add('reveal-pending');revealObserver.observe(el);}});
 document.querySelectorAll('.pipeline-step').forEach((el,i)=>el.style.setProperty('--reveal-delay',i*80+'ms'));
}
motionPreference.addEventListener('change',()=>{if(motionPreference.matches){revealObserver.disconnect();revealTargets.forEach(el=>el.classList.add('is-visible'));}syncIndicator();});
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{
 demos.filter(row=>!row.hidden).forEach((row,i)=>{row.classList.add('is-visible');if(!motionPreference.matches)row.animate([{opacity:.35,transform:'translateY(10px)'},{opacity:1,transform:'none'}],{duration:350,delay:Math.min(i*35,140),easing:'cubic-bezier(.22,1,.36,1)'});});
 syncNavigationSurface();
}));

// Spatial effects are decorative: original text, diagrams and media remain intact.
const hero=$('.hero');
const decor=document.createElement('div');decor.className='spatial-decor';decor.setAttribute('aria-hidden','true');
for(const name of ['stool','robot','cabinet','bed','chair','lamp','table','plant','sofa','shelf','vase','speaker','robotdog','humanoid','desk','officechair','microwave','washer','sink','bathtub','fridge','oven','toilet','shower']){
 const asset=document.createElement('span');asset.className=`hero-asset hero-asset-${name}`;
 const img=document.createElement('img');img.src=`assets/decor/${name}.webp?v=3`;img.alt='';img.width=512;img.height=512;img.decoding='async';img.draggable=false;
 asset.append(img);decor.append(asset);
}hero.prepend(decor);
new IntersectionObserver(entries=>{decor.classList.toggle('assets-paused',!entries[0].isIntersecting);},{threshold:0}).observe(decor);
let heroPointerFrame=0;
function resetHeroLight(){cancelAnimationFrame(heroPointerFrame);['--light-x','--light-y','--plane-x','--plane-y','--bear-rx','--bear-ry'].forEach(name=>hero.style.removeProperty(name));}
hero.addEventListener('pointermove',event=>{
 if(motionPreference.matches||!finePointer.matches||event.pointerType!=='mouse')return;
 cancelAnimationFrame(heroPointerFrame);const x=event.clientX,y=event.clientY;
 heroPointerFrame=requestAnimationFrame(()=>{const r=hero.getBoundingClientRect(),nx=Math.max(-.5,Math.min(.5,(x-r.left)/r.width-.5)),ny=Math.max(-.5,Math.min(.5,(y-r.top)/700-.5));hero.style.setProperty('--light-x',(50+nx*30)+'%');hero.style.setProperty('--light-y',(35+ny*20)+'%');hero.style.setProperty('--plane-x',nx*24+'px');hero.style.setProperty('--plane-y',ny*20+'px');hero.style.setProperty('--bear-rx',-ny*10+'deg');hero.style.setProperty('--bear-ry',nx*12+'deg');});
});
hero.addEventListener('pointerleave',resetHeroLight);
const mediaResets=[];
document.querySelectorAll('.demo-media').forEach(media=>{
 const video=$('video',media);let frame=0;
 const reset=()=>{cancelAnimationFrame(frame);media.classList.remove('is-tilting');['--media-rx','--media-ry','--shine-x','--shine-y'].forEach(name=>media.style.removeProperty(name));};mediaResets.push(reset);
 media.addEventListener('pointermove',event=>{
  if(motionPreference.matches||!finePointer.matches||event.pointerType!=='mouse'||!video.paused||media.matches(':focus-within'))return;
  cancelAnimationFrame(frame);const x=event.clientX,y=event.clientY;
  frame=requestAnimationFrame(()=>{const r=media.getBoundingClientRect(),nx=(x-r.left)/r.width,ny=(y-r.top)/r.height;if(ny>.8){reset();return;}media.classList.add('is-tilting');media.style.setProperty('--media-rx',(0.5-ny)*4+'deg');media.style.setProperty('--media-ry',(nx-.5)*5+'deg');media.style.setProperty('--shine-x',nx*100+'%');media.style.setProperty('--shine-y',ny*100+'%');});
 });
 media.addEventListener('pointerleave',reset);media.addEventListener('focusin',reset);video.addEventListener('play',reset);
});
const pipeline=$('.pipeline'),story=document.createElement('div');story.className='pipeline-story';pipeline.before(story);story.append(pipeline);
const steps=[...pipeline.querySelectorAll('.pipeline-step')],storyLayout=matchMedia('(min-width:1101px) and (min-height:800px)');let storyFrame=0;
function updateStory(){
 storyFrame=0;
 if(motionPreference.matches){steps.forEach(step=>{step.classList.remove('is-current');step.style.removeProperty('--step-progress');});return;}
 const r=story.getBoundingClientRect();
 let p;
 if(storyLayout.matches){const distance=Math.max(1,story.offsetHeight-pipeline.offsetHeight);p=Math.max(0,Math.min(1,(110-r.top)/distance));}
 else {const index=steps.reduce((best,step,i)=>Math.abs(step.getBoundingClientRect().top-innerHeight*.35)<Math.abs(steps[best].getBoundingClientRect().top-innerHeight*.35)?i:best,0);p=index/3+.15;}
 const active=Math.min(2,Math.floor(p*3));steps.forEach((step,i)=>{step.classList.toggle('is-current',i===active);step.style.setProperty('--step-progress',Math.max(0,Math.min(1,p*3-i)));});
}
function queueStory(){if(!storyFrame)storyFrame=requestAnimationFrame(updateStory);}
addEventListener('scroll',queueStory,{passive:true});addEventListener('resize',queueStory);document.fonts.ready.then(queueStory);new ResizeObserver(queueStory).observe(pipeline);
motionPreference.addEventListener('change',()=>{resetHeroLight();mediaResets.forEach(reset=>reset());queueStory();});finePointer.addEventListener('change',()=>{resetHeroLight();mediaResets.forEach(reset=>reset());});queueStory();

// Sticky filters follow the actual header height, including enlarged text and wrapping.
new ResizeObserver(()=>{
 document.documentElement.style.setProperty('--header-height',header.offsetHeight+'px');
}).observe(header);
document.querySelectorAll('.method-notes details').forEach(details=>{
 let openingAnimation;
 details.addEventListener('toggle',()=>{
  openingAnimation?.cancel();
  if(details.open&&!motionPreference.matches){
   const content=$('p',details);
   openingAnimation=content.animate([{opacity:0,transform:'translateY(-5px)'},{opacity:1,transform:'none'}],{duration:240,easing:'cubic-bezier(.22,1,.36,1)'});
  }
 });
});
demos.forEach(row=>{
 const video=$('video',row),media=$('.demo-media',row);
 function syncPlayback(){const playing=!video.paused&&!video.ended;row.classList.toggle('is-playing',playing);media.classList.toggle('is-playing',playing);}
 ['play','pause','ended','emptied'].forEach(event=>video.addEventListener(event,syncPlayback));
});

// Keep the complete prompt beside each video; feature the first and sixth visible scenes.
function composeGallery(){const visible=demos.filter(row=>!row.hidden);demos.forEach(row=>row.classList.remove('is-featured'));visible.forEach((row,i)=>row.classList.toggle('is-featured',visible.length<=2||i%5===0));}
composeGallery();
const filters=$('.filters'),filterHighlight=document.createElement('span');filterHighlight.className='filter-highlight';filterHighlight.setAttribute('aria-hidden','true');filters.prepend(filterHighlight);filters.classList.add('has-highlight');
function syncFilterHighlight(){const active=$('[data-filter].active',filters);if(!active)return;filterHighlight.style.width=active.offsetWidth+'px';filterHighlight.style.height=active.offsetHeight+'px';filterHighlight.style.transform=`translate(${active.offsetLeft}px,${active.offsetTop}px)`;}
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{composeGallery();syncFilterHighlight();}));
new ResizeObserver(syncFilterHighlight).observe(filters);document.fonts.ready.then(syncFilterHighlight);

const overviewFilm=$('.overview-film');let filmFrame=0;
function syncFilmScale(){filmFrame=0;if(motionPreference.matches||innerWidth<801||!overviewVideo.paused){overviewFilm.style.removeProperty('--film-scale');return;}const r=overviewFilm.getBoundingClientRect(),p=Math.min(1,Math.max(0,(innerHeight-r.top)/(innerHeight*.7)));overviewFilm.style.setProperty('--film-scale',(.965+.035*p).toFixed(4));}
function queueFilmScale(){if(!filmFrame)filmFrame=requestAnimationFrame(syncFilmScale);}
addEventListener('scroll',queueFilmScale,{passive:true});addEventListener('resize',queueFilmScale);overviewVideo.addEventListener('play',syncFilmScale);overviewVideo.addEventListener('pause',syncFilmScale);queueFilmScale();
motionPreference.addEventListener('change',syncFilmScale);
function syncFilterEdges(){filters.style.setProperty('--filter-fade-left',Math.min(18,Math.max(0,filters.scrollLeft))+'px');filters.style.setProperty('--filter-fade-right',Math.min(18,Math.max(0,filters.scrollWidth-filters.clientWidth-filters.scrollLeft))+'px');}
filters.addEventListener('scroll',syncFilterEdges,{passive:true});new ResizeObserver(syncFilterEdges).observe(filters);document.fonts.ready.then(syncFilterEdges);
