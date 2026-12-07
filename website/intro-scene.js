import * as THREE from './assets/vendor/three/three.module.js';
import { RoundedBoxGeometry } from './assets/vendor/three/RoundedBoxGeometry.js';

// An authored architectural illustration, separate from the paper's generated scenes.
export function createIntroScene(canvas, { thumbnail = false } = {}) {
 const renderer = new THREE.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'high-performance'});
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
 renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
 renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.12;
 const scene=new THREE.Scene(),room=new THREE.Group();scene.add(room);
 const camera=thumbnail?new THREE.OrthographicCamera(-5.5,5.5,5.5,-5.5,.1,150):new THREE.PerspectiveCamera(36,1,.1,150);
 const pieces=[],geometries=new Map(),materials=[],textures=[];
 const clamp=x=>Math.max(0,Math.min(1,x));
 const smooth=x=>{x=clamp(x);return x*x*(3-2*x);};
 const mix=(a,b,t)=>a+(b-a)*t;
 let seed=2718;const random=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
 function texture(kind){
  const c=document.createElement('canvas');c.width=c.height=256;const ctx=c.getContext('2d');
  const img=ctx.createImageData(256,256);
  for(let y=0;y<256;y++)for(let x=0;x<256;x++){
   const noise=random();let v;
   if(kind==='wood')v=180+13*Math.sin(x*.45+3*Math.sin(y*.023))+10*Math.sin(x*.085+y*.011)+noise*15;
   else if(kind==='fabric')v=205+noise*30-((x%3===0||y%3===0)?24:0);
   else v=180+noise*35+14*Math.sin(x*.045+y*.06+Math.sin(y*.03)*3);
   const i=(y*256+x)*4;img.data[i]=img.data[i+1]=img.data[i+2]=v;img.data[i+3]=255;
  }ctx.putImageData(img,0,0);
  const tex=new THREE.CanvasTexture(c);tex.wrapS=tex.wrapT=THREE.RepeatWrapping;tex.repeat.set(kind==='fabric'?4:1,kind==='fabric'?4:1);tex.colorSpace=THREE.SRGBColorSpace;textures.push(tex);return tex;
 }
 const fabric=texture('fabric'),wood=texture('wood'),stone=texture('stone');
 function material(color,opts={}){const m=new THREE.MeshStandardMaterial({color,roughness:.65,...opts});materials.push(m);return m;}
 const mat={
  plaster:material('#8d9c88',{roughness:.95}),ivory:material('#eee7d7',{roughness:.87}),dark:material('#243b32'),
  oak:material('#c9a477',{map:wood,roughness:.48}),walnut:material('#806044',{map:wood,roughness:.42}),
  linen:material('#f5e9cf',{map:fabric,bumpMap:fabric,bumpScale:.025,roughness:1}),
  moss:material('#79906a',{map:fabric,bumpMap:fabric,bumpScale:.02}),clay:material('#c48766',{map:fabric,roughness:.95}),
  brass:material('#d4b57a',{metalness:.78,roughness:.29}),black:material('#172622',{metalness:.4,roughness:.35}),
  ceramic:material('#d9bb93',{roughness:.3}),stone:material('#d9d7c9',{map:stone,roughness:.35}),
  leaf:material('#5b8350',{roughness:.65}),leafLight:material('#88a665'),soil:material('#302d23'),
  paper:material('#eee6cc'),book:material('#354e49'),terracotta:material('#af7658'),
  glow:material('#fff2ca',{emissive:'#ffce7b',emissiveIntensity:2.2,roughness:.3}),
  glass:material('#b8d5c8',{transparent:true,opacity:.4,metalness:.35,roughness:.12,depthWrite:false})
 };
 function geometry(key,make){if(!geometries.has(key))geometries.set(key,make());return geometries.get(key);}
 function mesh(parent,g,m,x=0,y=0,z=0){const o=new THREE.Mesh(g,m);o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;parent.add(o);return o;}
 function box(parent,x,y,z,w,h,d,m,r=.03){return mesh(parent,geometry(`b${w},${h},${d},${r}`,()=>r?new RoundedBoxGeometry(w,h,d,2,Math.min(r,w/2,h/2,d/2)):new THREE.BoxGeometry(w,h,d)),m,x,y,z);}
 function sphere(parent,x,y,z,sx,sy,sz,m){const o=mesh(parent,geometry('sphere',()=>new THREE.SphereGeometry(1,20,12)),m,x,y,z);o.scale.set(sx,sy,sz);return o;}
 function cylinder(parent,x,y,z,rt,rb,h,m){return mesh(parent,geometry(`c${rt},${rb},${h}`,()=>new THREE.CylinderGeometry(rt,rb,h,28)),m,x,y,z);}
 function tube(parent,points,r,m){const curve=new THREE.CatmullRomCurve3(points.map(p=>new THREE.Vector3(...p)));const g=new THREE.TubeGeometry(curve,40,r,8,false);geometries.set('tube'+geometries.size,g);return mesh(parent,g,m);}
 function piece(name,x,y,z,kind='object'){
  const group=new THREE.Group();group.position.set(x,y,z);room.add(group);
  const i=pieces.length,angle=i*2.39996;
  const base=group.position.clone();
  const spread=new THREE.Vector3(Math.sin(angle)*1.5,(kind==='floor'?-.7:kind==='wall'?.8:1.3+random()*1.3),Math.cos(angle)*1.2);
  if(kind==='wall')spread.set(x*.8,.5,z*.65);
  const fly=new THREE.Vector3(Math.sin(angle)*18,Math.cos(angle*.7)*10+2,Math.cos(angle)*16+9);
  if(kind==='wall')fly.set(x*6,5,z*6);if(kind==='floor')fly.set(x*3,-15,z*3+6);
  const spin=new THREE.Vector3((random()-.5)*2.4,(random()-.5)*3,(random()-.5)*1.8);
  pieces.push({group,base,spread,fly,spin,delay:random()*.22,kind,name});return group;
 }
 // Lighting: warm key, cool rim and soft ambient fill.
 scene.add(new THREE.HemisphereLight('#eaf6f0','#4c4633',1.65));
 const key=new THREE.DirectionalLight('#fff0ce',3.8);key.position.set(-3,10,7);key.castShadow=true;key.shadow.mapSize.set(1024,1024);key.shadow.camera.left=-7;key.shadow.camera.right=7;key.shadow.camera.top=7;key.shadow.camera.bottom=-7;key.shadow.normalBias=.025;key.shadow.bias=-.00015;scene.add(key);
 const rim=new THREE.DirectionalLight('#91ccb8',2.8);rim.position.set(5,6,-6);scene.add(rim);
 // A floating architectural plinth and individually articulated floorboards.
 const plinth=piece('foundation',0,-.3,0,'floor');box(plinth,0,0,0,8.15,.34,6.5,mat.dark,.12);box(plinth,0,.17,0,8.02,.035,6.38,mat.brass,.01);
 for(let i=0;i<12;i++){const plank=piece('oak floorboard',-3.66+i*.665,-.065,0,'floor');box(plank,0,0,0,.65,.12,6.28,mat.oak,.015);}
 // Rear wall: broad plaster panels, a walnut acoustic bay, and brass reveals.
 for(let i=0;i<3;i++){const wall=piece('rear wall',-2.65+i*2.65,1.8,-3.15,'wall');box(wall,0,0,0,2.63,3.7,.14,i===2?mat.walnut:mat.plaster,.025);box(wall,0,-1.69,.1,2.6,.12,.08,mat.oak,.015);if(i===2)for(let j=0;j<16;j++)box(wall,-1.2+j*.16,0,.12,.045,3.5,.08,mat.oak,.01);}
 const left=piece('window wall',-4,1.8,0,'wall');
 box(left,0,0,-2.74,.15,3.7,.8,mat.ivory);box(left,0,0,2.72,.15,3.7,.8,mat.ivory);box(left,0,1.58,0,.15,.52,4.8,mat.ivory);box(left,0,-1.5,0,.15,.62,4.8,mat.ivory);
 box(left,.03,.02,0,.045,2.65,4.7,mat.glass,.01);
 for(const z of [-2.3,-.77,.77,2.3])box(left,.13,.04,z,.1,2.8,.065,mat.brass,.01);box(left,.13,.1,0,.1,.065,4.68,mat.brass,.01);box(left,.15,-1.16,0,.3,.1,4.85,mat.stone,.02);
 // A framed abstract composition with relief and a picture light.
 const artwork=piece('artwork',-.7,2.35,-3.02);
 box(artwork,0,0,0,2.3,1.33,.1,mat.walnut,.025);box(artwork,0,0,.065,2.15,1.18,.04,mat.paper,.01);
 const artCircle=cylinder(artwork,-.4,.1,.11,.34,.34,.02,mat.terracotta);artCircle.rotation.x=Math.PI/2;
 box(artwork,.35,-.13,.11,.65,.8,.025,mat.moss,.01);box(artwork,.63,.18,.13,.06,.65,.02,mat.brass,.01);
 tube(artwork,[[-.7,.77,0],[-.7,.85,.25],[.7,.85,.25]],.025,mat.brass);box(artwork,0,.83,.25,1.5,.045,.07,mat.glow,.02);
 // Sofas have independent upholstered modules, piping and loose pillows.
 const sofaBase=piece('sofa walnut frame',-.45,.32,-1.9);box(sofaBase,0,0,0,4.3,.28,1.65,mat.walnut,.1);
 for(const x of [-1.9,1.9])for(const z of [-.6,.6])cylinder(sofaBase,x,-.18,z,.055,.04,.3,mat.brass);
 for(let i=0;i<3;i++){
  const seat=piece('upholstered seat',-1.8+i*1.35,.66,-1.82);box(seat,0,0,0,1.29,.38,1.38,mat.linen,.16);
  const seam=box(seat,0,-.035,0,1.3,.018,1.39,mat.ivory,.15);seam.receiveShadow=false;
  const back=piece('sofa back',-1.8+i*1.35,1.23,-2.51);const b=box(back,0,0,0,1.3,1.04,.3,mat.linen,.14);b.rotation.x=-.12;
 }
 for(const x of [-2.65,1.47]){const arm=piece('sofa arm',x,.94,-1.92);box(arm,0,0,0,.32,.83,1.68,mat.linen,.15);}
 const chaise=piece('chaise',1.08,.59,-.65);box(chaise,0,-.22,0,1.13,.22,1.7,mat.walnut,.08);box(chaise,0,.07,0,1.19,.38,1.85,mat.linen,.16);
 for(let i=0;i<4;i++){const pillow=piece('loose cushion',-2.1+i*.95,1.17,-2.22);const c=box(pillow,0,0,0,.55,.56,.2,i%2?mat.clay:mat.moss,.15);c.rotation.set(-.18,0,(i%2?.14:-.17));}
 // Textile rug with subtle woven rails and a contrasting double border.
 const rug=piece('woven rug',.2,.025,.8);box(rug,0,0,0,5.45,.035,3.8,mat.walnut,.12);box(rug,0,.023,0,5.27,.018,3.62,mat.linen,.1);box(rug,0,.035,0,4.95,.008,3.3,mat.ceramic,.09);box(rug,0,.044,0,4.85,.008,3.2,mat.linen,.08);
 for(let i=0;i<34;i++)box(rug,-2.35+i*.14,.055,0,.008,.003,3.03,mat.ceramic,0);
 // Nested stone / smoked-glass coffee tables.
 const coffee=piece('travertine table',.05,.65,.65);cylinder(coffee,-.45,-.28,0,.19,.22,.56,mat.stone);cylinder(coffee,.45,-.28,0,.19,.22,.56,mat.stone);const top=cylinder(coffee,0,.04,0,.92,.92,.14,mat.stone);top.scale.z=.75;
 const glassTable=piece('glass side table',1.13,.44,1.16);cylinder(glassTable,0,0,0,.59,.59,.06,mat.glass);for(let i=0;i<3;i++){const a=i*Math.PI*2/3;cylinder(glassTable,Math.cos(a)*.42,-.2,Math.sin(a)*.42,.025,.025,.4,mat.brass);}
 const book1=piece('design books',-.25,.81,.65);box(book1,0,0,0,.63,.085,.42,mat.book,.008);box(book1,.03,.08,.02,.56,.07,.38,mat.paper,.008);box(book1,.03,.124,.02,.57,.015,.39,mat.clay,.005);
 const tray=piece('ceramic tray',.48,.8,.47);cylinder(tray,0,0,0,.2,.2,.035,mat.brass);cylinder(tray,-.06,.08,0,.065,.065,.14,mat.ivory);cylinder(tray,.08,.04,.03,.06,.06,.065,mat.terracotta);
 function vase(parent,x,y,z,m){const points=[[.12,0],[.22,.06],[.25,.2],[.19,.38],[.09,.46],[.085,.57]].map(p=>new THREE.Vector2(...p));const g=new THREE.LatheGeometry(points,28);geometries.set('vase'+geometries.size,g);return mesh(parent,g,m,x,y,z);}
 const flowers=piece('vase and stems',1.13,.48,1.16);vase(flowers,0,0,0,mat.ceramic);
 for(let i=0;i<3;i++){tube(flowers,[[0,.4,0],[(i-1)*.1,.8,0],[(i-1)*.2,1,.06]],.008,mat.brass);sphere(flowers,(i-1)*.2,1,.06,.08,.06,.07,mat.terracotta);}
 // Sculpted lounge chair with a visible wooden shell and rounded upholstery.
 const chair=piece('lounge chair',-2.45,.65,1.48);chair.rotation.y=.32;
 for(const x of [-.43,.43])for(const z of [-.4,.4]){const leg=cylinder(chair,x,-.35,z,.035,.025,.65,mat.walnut);leg.rotation.z=x*.2;}
 box(chair,0,-.04,0,1.12,.16,1.19,mat.walnut,.12);box(chair,0,.09,0,1.07,.23,1.1,mat.moss,.12);const chairback=box(chair,0,.6,-.48,1.1,.98,.17,mat.walnut,.12);chairback.rotation.x=-.15;const cb=box(chair,0,.6,-.36,1.04,.88,.22,mat.moss,.12);cb.rotation.x=-.15;
 for(const x of [-.56,.56]){box(chair,x,.38,0,.095,.1,1.1,mat.walnut,.04);cylinder(chair,x,.17,.35,.027,.027,.4,mat.brass);}
 // Arcing floor lamp, fabric shade, and a warm local pool of light.
 const lamp=piece('arc lamp',-3.05,0,-1.62);cylinder(lamp,0,.08,0,.37,.4,.15,mat.black);
 tube(lamp,[[0,.15,0],[0,1.8,0],[.1,2.6,0],[.7,2.85,0],[1.05,2.52,0]],.028,mat.brass);
 cylinder(lamp,1.05,2.28,0,.25,.43,.44,mat.linen);sphere(lamp,1.05,2.12,0,.12,.08,.12,mat.glow);
 const lampLight=new THREE.PointLight('#ffcc88',5,3,2);lampLight.position.set(1.05,2,0);lamp.add(lampLight);
 // Sideboard doors, slatted fronts, individual books and ceramic objects.
 const cabinet=piece('sideboard',2.95,.63,-1.1);box(cabinet,0,0,0,1.23,1.05,2.25,mat.walnut,.05);box(cabinet,0,.57,0,1.32,.11,2.34,mat.stone,.035);
 for(let i=0;i<26;i++)box(cabinet,.63,0,-1.05+i*.083,.035,.87,.035,mat.oak,.008);
 for(const z of [-.72,.72])box(cabinet,.67,.08,z,.035,.22,.025,mat.brass,.008);
 const ceramics=piece('sideboard ceramics',2.95,1.27,-1.65);vase(ceramics,0,0,0,mat.ivory);vase(ceramics,.02,0,.49,mat.terracotta).scale.setScalar(.67);
 const stack=piece('stacked books',2.95,1.32,-.57);for(let i=0;i<3;i++){const b=box(stack,0,i*.08,0,.7,.075,.42,i%2?mat.paper:mat.book,.008);b.rotation.y=(i-1)*.08;}
 // Branches, stems and individual curved-looking leaves instead of block foliage.
 function plantAt(x,z,scale){const g=piece('botanical arrangement',x,0,z);cylinder(g,0,.29,0,.31,.24,.57,mat.terracotta);cylinder(g,0,.58,0,.28,.28,.025,mat.soil);
  for(let j=0;j<5;j++){const a=j*2.4,tx=Math.cos(a)*.4,tz=Math.sin(a)*.4;const h=1.1+j*.16;tube(g,[[0,.5,0],[tx*.4,h*.7,tz*.4],[tx,h,tz]],.012,mat.leaf);
   for(let k=0;k<3;k++){const leaf=sphere(g,tx+(k-1)*.14,h-k*.17,tz+(k%2?.12:-.1),.22,.035,.105,k%2?mat.leaf:mat.leafLight);leaf.rotation.set(.35,a+k*.8,-.35+k*.28);}}
  g.scale.setScalar(scale);return g;}
 plantAt(3.12,2.15,1.25);plantAt(-3.2,2.25,.65);
 // Suspended sculptural brass pendant with three warm globes.
 const pendant=piece('pendant',1.75,3.5,.35);cylinder(pendant,0,-.45,0,.012,.012,.9,mat.brass);tube(pendant,[[-.7,-.92,0],[0,-.9,.1],[.7,-.92,0]],.018,mat.brass);for(const x of [-.7,0,.7])sphere(pendant,x,-1.04,x===0?.1:0,.16,.16,.16,mat.glow);
 // Thin architectural orbit guides and a quiet star field frame the room.
 const guides=new THREE.Group();scene.add(guides);
 const guideMat=new THREE.LineBasicMaterial({color:'#9dbda5',transparent:true,opacity:.22});materials.push(guideMat);
 for(const r of [5.4,6.4]){const pts=[];for(let i=0;i<=128;i++){const a=i/128*Math.PI*2;pts.push(new THREE.Vector3(Math.cos(a)*r,-.7,Math.sin(a)*r));}const g=new THREE.BufferGeometry().setFromPoints(pts);geometries.set('guide'+r,g);guides.add(new THREE.Line(g,guideMat));}
 const dots=new Float32Array(240*3);for(let i=0;i<dots.length;i+=3){dots[i]=(random()-.5)*25;dots[i+1]=(random()-.5)*13;dots[i+2]=(random()-.5)*22;}
 const dotGeo=new THREE.BufferGeometry();dotGeo.setAttribute('position',new THREE.BufferAttribute(dots,3));geometries.set('dots',dotGeo);const dotMat=new THREE.PointsMaterial({color:'#c0d3b9',size:.025,transparent:true,opacity:.5});materials.push(dotMat);const dust=new THREE.Points(dotGeo,dotMat);scene.add(dust);
 // A single batched burst: glowing cores and fine ballistic trails, no DOM particles.
 const sparkCount=420,sparkPositions=new Float32Array(sparkCount*3),sparkColors=new Float32Array(sparkCount*3),trailPositions=new Float32Array(sparkCount*6),sparkSeeds=[];
 for(let i=0;i<sparkCount;i++){
  const angle=random()*Math.PI*2,z=random()*2-1,r=Math.sqrt(1-z*z),speed=3+random()*8;
  sparkSeeds.push({x:(random()-.5)*3,y:.6+random()*1.6,z:(random()-.5)*2,vx:Math.cos(angle)*r*speed,vy:z*speed*.75+2,vz:Math.sin(angle)*r*speed,delay:random()*.32,life:.7+random()*1.05});
  const color=new THREE.Color().setHSL(.075+random()*.065,.8,.58+random()*.25);color.toArray(sparkColors,i*3);
 }
 const sparkGeo=new THREE.BufferGeometry();sparkGeo.setAttribute('position',new THREE.BufferAttribute(sparkPositions,3).setUsage(THREE.DynamicDrawUsage));sparkGeo.setAttribute('color',new THREE.BufferAttribute(sparkColors,3));geometries.set('sparks',sparkGeo);
 const sparkMat=new THREE.ShaderMaterial({transparent:true,depthWrite:false,depthTest:false,blending:THREE.AdditiveBlending,vertexColors:true,uniforms:{strength:{value:0},pixelRatio:{value:renderer.getPixelRatio()}},
  vertexShader:`uniform float pixelRatio; varying vec3 tint; void main(){tint=color;vec4 p=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*p;gl_PointSize=clamp(90./max(1.,-p.z),2.,9.)*pixelRatio;}`,
  fragmentShader:`uniform float strength;varying vec3 tint;void main(){float r=length(gl_PointCoord-.5)*2.;float glow=exp(-r*r*5.)*(1.-smoothstep(.65,1.,r));gl_FragColor=vec4(mix(tint,vec3(1.,.95,.8),exp(-r*r*35.)),glow*strength);}`});materials.push(sparkMat);
 const sparks=new THREE.Points(sparkGeo,sparkMat);sparks.frustumCulled=false;sparks.renderOrder=10;scene.add(sparks);
 const trailGeo=new THREE.BufferGeometry();trailGeo.setAttribute('position',new THREE.BufferAttribute(trailPositions,3).setUsage(THREE.DynamicDrawUsage));geometries.set('spark trails',trailGeo);
 const trailMat=new THREE.LineBasicMaterial({color:'#ffcf83',transparent:true,opacity:0,depthWrite:false,depthTest:false,blending:THREE.AdditiveBlending});materials.push(trailMat);
 const trails=new THREE.LineSegments(trailGeo,trailMat);trails.frustumCulled=false;trails.renderOrder=9;scene.add(trails);
 function updateSparks(t){
  const age=(t-4.35)/1.9;
  sparks.visible=trails.visible=age>0&&age<2;
  if(!sparks.visible)return;
  sparkMat.uniforms.strength.value=(1-smooth((age-.4)/1.45))*.95;
  trailMat.opacity=(1-smooth((age-.25)/1.3))*.36;
  sparkSeeds.forEach((p,i)=>{
   const a=Math.max(0,age-p.delay),alive=age>=p.delay&&a<p.life;
   const d=alive?a:0,tail=Math.max(0,d-.045-.025*Math.min(d,1));
   function position(time,out,offset){const drag=(1-Math.exp(-time*1.15))/1.15;out[offset]=p.x+p.vx*drag;out[offset+1]=p.y+p.vy*drag-1.6*time*time;out[offset+2]=p.z+p.vz*drag;if(!alive)out[offset+1]=-1000;}
   position(d,sparkPositions,i*3);position(d,trailPositions,i*6);position(tail,trailPositions,i*6+3);
  });
  sparkGeo.attributes.position.needsUpdate=true;trailGeo.attributes.position.needsUpdate=true;
 }
 const bases=pieces.map(p=>({rotation:p.group.rotation.clone(),scale:p.group.scale.clone()}));
 let width=1,height=1;
 function resize(w,h){width=w;height=h;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
 function render(t){
  const entrance=smooth(t/1.4),separate=smooth((t-2.65)/1.9),launch=smooth((t-5.1)/2.15);
  const pop=1-Math.exp(-5*clamp(t/1.4))*Math.cos(7*clamp(t/1.4));
  room.scale.setScalar(t<1.4?.62+.38*pop:1);
  room.rotation.y=-.08+smooth(t/5.5)*.19;
  pieces.forEach((p,i)=>{
   const local=smooth((t-2.65-p.delay)/1.9),fly=Math.pow(Math.max(0,(t-5.05-p.delay)/2.0),2.2);
   p.group.position.copy(p.base).addScaledVector(p.spread,local).addScaledVector(p.fly,fly);
   p.group.position.y-=(1-entrance)*(p.kind==='floor'?1:2.1+p.delay*3);
   p.group.rotation.set(bases[i].rotation.x+p.spin.x*(local*.08+fly),bases[i].rotation.y+p.spin.y*(local*.08+fly),bases[i].rotation.z+p.spin.z*(local*.08+fly));
  });
  const portrait=width/height<.85;
  const radius=(portrait?36:16.8)-smooth(t/2.8)*1.5-separate*.3-launch*4.2;
  const theta=.6-smooth(t/5.2)*.16+launch*.12;
  camera.position.set(Math.sin(theta)*radius,portrait?10.6:9.1-launch*1.3,Math.cos(theta)*radius);
  camera.lookAt(0,.9+separate*.55,0);
  guides.rotation.y=t*.025;guideMat.opacity=.18*(1-launch);dust.rotation.y=t*.012;dotMat.opacity=.36*(1-launch);
  updateSparks(t);
  if(thumbnail){
   guides.visible=false;dust.visible=false;sparks.visible=false;trails.visible=false;
   camera.position.set(11,10,14);camera.lookAt(0,1.1,0);
  }
  renderer.render(scene,camera);
 }
 function dispose(){renderer.setAnimationLoop(null);geometries.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());textures.forEach(t=>t.dispose());renderer.dispose();}
 return{resize,render,dispose,objectCount:pieces.length};
}
