// Authored decorative assets. Rendered once to transparent PNGs; no WebGL loop on the homepage.
import * as T from '../vendor/three/three.module.js';
import {RoundedBoxGeometry} from '../vendor/three/RoundedBoxGeometry.js';
export function renderAsset(name){
 const renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true});renderer.setSize(768,768);renderer.setPixelRatio(1);renderer.setClearColor(0,0);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1;renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
 const scene=new T.Scene(),group=new T.Group();scene.add(group);
 const camera=new T.PerspectiveCamera(32,1,.1,100);camera.position.set(5,3.8,6);
 scene.add(new T.HemisphereLight('#ffffff','#617564',1.65));const light=new T.DirectionalLight('#fff3dc',2.4);light.position.set(-3,7,5);scene.add(light);const rim=new T.DirectionalLight('#d7efec',1.25);rim.position.set(4,2,-3);scene.add(rim);
 light.castShadow=true;light.shadow.mapSize.set(2048,2048);Object.assign(light.shadow.camera,{left:-3,right:3,top:3,bottom:-3,near:.1,far:20});light.shadow.normalBias=.015;light.shadow.bias=-.0001;
 // Soft studio panels supply real highlights on metal, glazed ceramic and glass.
 const studio=new T.Scene();studio.background=new T.Color('#69747b');
 for(const [x,y,z,w,h,power] of [[-3,3,3,3,4,5],[3,2,-2,2,3,3],[0,5,0,4,4,3]]){const panel=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({color:new T.Color().setScalar(power),side:T.DoubleSide}));panel.position.set(x,y,z);panel.lookAt(0,0,0);studio.add(panel);}
 const pmrem=new T.PMREMGenerator(renderer),environment=pmrem.fromScene(studio,.12);scene.environment=environment.texture;scene.environmentIntensity=.65;pmrem.dispose();studio.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});
 const textures=[];let noiseSeed=904;const random=()=>{noiseSeed=(noiseSeed*1664525+1013904223)>>>0;return noiseSeed/4294967296;};
 function surface(kind){const c=document.createElement('canvas');c.width=c.height=512;const ctx=c.getContext('2d'),img=ctx.createImageData(512,512);
  for(let y=0;y<512;y++)for(let x=0;x<512;x++){const n=random();let v;if(kind==='wood'){const grain=x+8*Math.sin(y*.018)+3*Math.sin(y*.053);v=188+19*Math.sin(grain*.12)+9*Math.sin(grain*.8)+n*15;}else if(kind==='fabric'){v=188+n*34-((x%5===0||y%5===0)?30:0);}else{v=223+n*15-24*Math.pow(Math.max(0,Math.sin(x*.021+y*.037+Math.sin(y*.03))),15);}const i=(y*512+x)*4;img.data[i]=img.data[i+1]=img.data[i+2]=v;img.data[i+3]=255;}ctx.putImageData(img,0,0);const tex=new T.CanvasTexture(c);tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=renderer.capabilities.getMaxAnisotropy();textures.push(tex);return tex;}
 const woodMap=surface('wood'),fabricMap=surface('fabric'),stoneMap=surface('stone');

 const m=(c,roughness=.6,metalness=0)=>new T.MeshPhysicalMaterial({color:c,roughness,metalness});
 const ivory=m('#f5eee0'),sage=m(({stool:'#cf6531',chair:'#137f91',bed:'#246c81',plant:'#287a3c',sofa:'#b74e30'})[name]||'#28694d'),wood=m('#945124'),dark=m('#233d35'),gold=m('#d09b37',.3,.65),white=m(name==='robot'?'#e8aa29':'#edf2ed',.3),screen=m('#203c40',.23),blue=m('#31c7e1',.2);
 wood.map=woodMap;wood.bumpMap=woodMap;wood.bumpScale=.014;wood.roughness=.38;wood.clearcoat=.22;
 const upholstered=['stool','sofa','chair','bed','officechair'].includes(name);sage.roughness=upholstered?.95:.24;sage.clearcoat=upholstered?0:.45;
 if(upholstered){sage.map=fabricMap;sage.bumpMap=fabricMap;sage.bumpScale=.018;sage.sheen=.45;sage.sheenColor.set('#d4d9d0');ivory.map=fabricMap;ivory.bumpMap=fabricMap;ivory.bumpScale=.01;}
 else{ivory.map=stoneMap;ivory.roughness=.3;ivory.clearcoat=.4;}
 white.roughness=.22;white.clearcoat=.6;gold.metalness=.92;gold.roughness=.23;screen.roughness=.11;screen.metalness=.35;screen.clearcoat=1;dark.roughness=.48;
 const chrome=m('#a8b0b4',.2,.95),rubber=m('#202326',.86),glass=m('#536b73',.08,.3);glass.clearcoat=1;
 function mesh(g,mat,x,y,z){const o=new T.Mesh(g,mat);o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;group.add(o);return o;}
 function box(x,y,z,w,h,d,mat,r=.06){return mesh(new RoundedBoxGeometry(w,h,d,3,Math.min(r,w/2,h/2,d/2)),mat,x,y,z);}
 function cyl(x,y,z,r1,r2,h,mat){return mesh(new T.CylinderGeometry(r1,r2,h,48),mat,x,y,z);}
 function ball(x,y,z,r,mat){return mesh(new T.SphereGeometry(r,32,20),mat,x,y,z);}
 function disc(x,y,z,r,mat){const o=cyl(x,y,z,r,r,.045,mat);o.rotation.x=Math.PI/2;return o;}
 function ring(x,y,z,r,t,mat,axis='z'){const o=mesh(new T.TorusGeometry(r,t,16,64),mat,x,y,z);if(axis==='y')o.rotation.x=-Math.PI/2;return o;}
 function tube(points,r,mat){return mesh(new T.TubeGeometry(new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p))),40,r,12,false),mat,0,0,0);}
 function basin(x,y,z,sx,sz,depth,mat){const profile=[[.03,0],[.4,0],[.67,depth*.14],[.85,depth*.6],[.96,depth],[1,depth*1.07],[1.05,depth],[.98,depth*.5],[.8,-.04],[.03,-.06]].map(p=>new T.Vector2(...p));const o=mesh(new T.LatheGeometry(profile.reverse(),96),mat,x,y,z);o.scale.set(sx,1,sz);return o;}
 function screw(x,y,z,r=.018){disc(x,y,z,r,chrome);box(x,y,z+.026,r*1.2,.004,.002,rubber,.001);}
 if(name==='microwave'){
  box(0,0,0,1.9,1.05,1,sage,.1);box(-.2,0,.51,1.27,.82,.045,dark,.045);box(-.23,0,.54,1.02,.61,.025,screen,.035);
  box(.44,0,.59,.06,.65,.06,gold,.025);box(.73,.29,.53,.24,.13,.03,blue,.02);
  for(const y of [-.05,-.29])disc(.74,y,.55,.085,gold);
  for(let i=0;i<7;i++)box(-.7+i*.15,.53,0,.065,.015,.6,dark,.006);
 }
 if(name==='washer'){
  box(0,0,0,1.3,1.65,1.12,white,.09);box(0,.62,.57,1.15,.24,.035,sage,.035);disc(.34,.63,.61,.09,gold);box(-.27,.64,.6,.36,.09,.02,screen,.015);
  disc(0,-.12,.59,.47,rubber);disc(0,-.12,.62,.38,chrome);ring(0,-.12,.65,.405,.045,chrome);disc(0,-.12,.68,.32,glass);ring(0,-.12,.715,.28,.014,chrome);
  box(.32,-.1,.72,.06,.22,.04,ivory,.02);box(0,-.68,.59,1.1,.05,.025,sage,.01);
 }
 if(name==='sink'){
  box(0,-.3,0,1.5,.85,.85,wood,.05);box(0,.18,0,1.65,.12,.97,ivory,.04);
  basin(0,.24,.05,.57,.32,.2,white);cyl(0,.25,.05,.045,.045,.012,chrome);
  for(const x of [-.36,.36]){box(x,-.28,.44,.65,.65,.025,sage,.025);box(x,-.05,.48,.24,.025,.025,gold,.01);}
  cyl(0,.57,-.32,.035,.035,.7,gold);box(0,.91,-.15,.07,.06,.35,gold,.025);cyl(.24,.29,-.32,.035,.035,.14,gold);
  for(const x of [-.61,.61])for(const z of [-.3,.3])cyl(x,-.86,z,.035,.035,.3,gold);
 }
 if(name==='bathtub'){
  basin(0,-.48,0,1.15,.55,.63,white);cyl(-.65,-.46,0,.05,.05,.015,chrome);
  for(const x of [-.75,.75])for(const z of [-.34,.34])ball(x,-.62,z,.1,gold);
  cyl(-.97,.41,-.43,.035,.035,.72,gold);box(-.97,.78,-.25,.07,.06,.4,gold,.025);
  box(.7,.19,.0,.3,.1,1.31,ivory,.035);
 }
 if(name==='fridge'){
  box(0,0,0,1.04,2.1,.95,sage,.12);box(0,.65,.49,.95,.72,.055,sage,.06);box(0,-.4,.49,.95,1.27,.055,sage,.06);box(0,.22,.53,.92,.028,.025,dark,.01);
  for(const y of [.64,-.2])box(-.29,y,.57,.04,.36,.06,gold,.02);box(.12,.66,.54,.2,.16,.02,ivory,.01);
 }
 if(name==='oven'){
  box(0,0,0,1.35,1.38,1.05,dark,.06);box(0,.49,.54,1.22,.3,.04,wood,.03);box(0,-.18,.55,1.16,.87,.04,screen,.04);
  box(0,-.18,.58,.9,.58,.02,glass,.03);for(let i=0;i<4;i++)box(0,-.36+i*.12,.595,.72,.012,.008,chrome,.003);box(0,.19,.63,.95,.065,.06,gold,.02);for(const x of [-.39,.39])disc(x,.5,.58,.085,gold);
  for(const x of [-.32,.32])for(const z of [-.25,.25])cyl(x,.7,z,.2,.2,.025,gold);
 }
 if(name==='toilet'){
  box(0,-.48,.1,.43,.68,.58,white,.15);const bowl=ball(0,-.08,.2,.5,white);bowl.scale.set(1,.62,1.35);
  basin(0,-.12,.23,.41,.53,.27,white);const seat=ring(0,.18,.23,.39,.045,ivory,'y');seat.scale.y=1.3;
  box(0,.26,-.37,.79,.82,.3,white,.09);box(0,.7,-.37,.84,.06,.36,ivory,.035);cyl(.15,.745,-.37,.055,.055,.025,gold);
 }
 if(name==='shower'){
  box(0,-1,0,1.25,.12,1.1,ivory,.04);box(0,0,-.48,1.25,2.1,.08,sage,.03);
  for(let i=0;i<5;i++)box(-.48+i*.24,0,-.43,.012,2.02,.008,gold,.002);
  cyl(.14,.05,-.31,.025,.025,1.85,gold);box(.14,.99,-.08,.045,.045,.5,gold,.015);cyl(.14,.95,.16,.26,.26,.055,dark);
  box(.14,-.28,-.25,.5,.06,.12,gold,.025);for(const x of [-.03,.3])ball(x,-.28,-.17,.04,white);
 }
 if(name==='stool'){
  cyl(0,.12,0,.72,.7,.2,wood);cyl(0,.25,0,.69,.71,.2,sage);
  for(const x of [-.43,.43])for(const z of [-.43,.43]){const leg=cyl(x,-.48,z,.065,.045,1.1,wood);leg.rotation.z=-x*.2;leg.rotation.x=z*.2;}
  for(const z of [-.43,.43])box(0,-.65,z,.92,.055,.055,gold,.02);
  for(const x of [-.43,.43])box(x,-.65,0,.055,.055,.9,wood,.02);
 }
 if(name==='cabinet'){
  box(0,0,0,2,1.32,.85,wood);box(0,.71,0,2.12,.12,.95,ivory,.04);
  for(const x of [-.92,.92])for(const z of [-.3,.3])cyl(x,-.83,z,.035,.025,.38,gold);
  for(let i=0;i<20;i++)box(-.93+i*.098,0,.447,.045,1.15,.055,i%3?wood:gold,.01);
  for(const x of [-.13,.13])box(x,.06,.51,.03,.3,.035,gold,.01);
  cyl(-.58,.9,0,.21,.2,.22,dark);cyl(-.58,1.1,0,.13,.21,.22,ivory);cyl(-.58,1.27,0,.085,.13,.15,ivory);
  box(.48,.81,0,.56,.09,.44,sage,.01);box(.45,.88,0,.52,.06,.4,ivory,.01);
 }
 if(name==='bed'){
  box(0,-.38,0,2.05,.3,2.7,wood);box(0,-.12,0,2,.35,2.65,ivory,.14);
  box(0,.35,-1.25,2.15,1.25,.22,sage,.13);
  for(const x of [-.85,.85])for(const z of [-1,1])cyl(x,-.66,z,.045,.035,.4,gold);
  for(const x of [-.5,.5]){const p=box(x,.15,-.82,.85,.22,.6,ivory,.1);p.rotation.x=.1;}
  box(0,.08,.5,2.02,.16,1.45,sage,.08);
  for(let i=0;i<9;i++)box(-.9+i*.225,.164,.5,.012,.008,1.28,ivory,.003);
  box(0,-.05,1.24,2.02,.35,.13,sage,.04);
 }
 if(name==='chair'){
  box(0,-.15,0,1.25,.22,1.2,wood);box(0,.03,0,1.2,.26,1.14,sage,.12);box(0,.65,-.48,1.25,1,.25,sage,.14);
  for(const x of [-.65,.65]){box(x,.35,0,.13,.13,1.2,wood);for(const z of [-.4,.4])cyl(x,-.55,z,.045,.035,.8,wood);}
 }
 if(name==='lamp'){
  cyl(0,-1.25,0,.47,.5,.12,dark);cyl(0,0,0,.035,.035,2.5,gold);cyl(0,1.04,0,.35,.68,.7,sage);cyl(0,.7,0,.62,.62,.02,gold);ball(0,.72,0,.13,white);
 }
 if(name==='table'){
  cyl(0,0,0,.95,.95,.15,ivory);for(const x of [-.55,.55])cyl(x,-.45,0,.18,.23,.8,wood);
  box(-.22,.14,0,.65,.1,.48,sage,.015);box(-.2,.22,.02,.6,.06,.42,ivory,.01);cyl(.45,.19,.1,.1,.09,.22,gold);
 }
 if(name==='plant'){
  cyl(0,-.65,0,.38,.29,.65,wood);cyl(0,-.32,0,.34,.34,.03,wood);
  for(let i=0;i<7;i++){const a=i*2.4,h=.5+i*.13,x=Math.cos(a)*.35,z=Math.sin(a)*.35;const stem=cyl(x*.5,h/2-.32,z*.5,.016,.016,h+.1,dark);stem.rotation.z=-x*.6;stem.rotation.x=z*.6;
   for(let j=0;j<2;j++){const leaf=ball(x+(j?-.12:.12),h-.32-j*.25,z,.3,sage);leaf.scale.set(1,.2,.52);leaf.rotation.set(.3,a+j,-.3);}}
 }
 if(name==='sofa'){
  box(0,-.3,0,2.35,.3,1,wood);box(0,.35,-.43,2.3,.95,.25,sage,.16);
  for(const x of [-.57,.57]){box(x,-.04,0,1.08,.3,.95,sage,.12);box(x,.4,-.24,.55,.5,.2,ivory,.09);}
  for(const x of [-1.12,1.12])box(x,.02,0,.25,.65,1.1,sage,.13);
  for(const x of [-.9,.9])for(const z of [-.33,.33])cyl(x,-.61,z,.04,.03,.4,gold);
 }
 if(name==='shelf'){
  for(const x of [-.7,.7])box(x,0,0,.12,2.5,.6,wood,.025);
  box(0,0,-.29,1.4,2.5,.05,sage,.015);
  for(const y of [-1.18,-.38,.42,1.18])box(0,y,0,1.45,.1,.65,wood,.02);
  for(let i=0;i<5;i++)box(-.5+i*.18,-.84,0,.12,.57,.39,[sage,gold,ivory,blue,dark][i],.01);
  for(let i=0;i<3;i++)box(-.22,.52+i*.13,0,.72,.1,.4,[ivory,sage,gold][i],.01);
  cyl(.25,-.15,0,.18,.23,.4,gold);
 }
 if(name==='vase'){
  cyl(0,-.25,0,.43,.3,.65,sage);ball(0,.07,0,.43,sage);cyl(0,.42,0,.14,.28,.5,sage);cyl(0,.69,0,.16,.16,.05,gold);
  for(let i=0;i<3;i++){const stem=cyl((i-1)*.15,1,0,.012,.012,.7,gold);stem.rotation.z=(1-i)*.3;ball((i-1)*.25,1.35,0,.13,i===1?gold:wood);}
 }
 if(name==='speaker'){
  box(0,0,0,.95,1.6,.72,wood,.1);box(0,0,.36,.83,1.45,.06,dark,.07);
  for(const [y,r] of [[-.28,.29],[.47,.14]]){const cone=cyl(0,y,.42,r,r,.05,gold);cone.rotation.x=Math.PI/2;const core=cyl(0,y,.46,r*.76,r*.76,.06,screen);core.rotation.x=Math.PI/2;ball(0,y,.5,r*.3,dark);}
 }
 // Stylized, authored interpretations of Unitree Go2 / G1 silhouettes, not official CAD.
 function link(a,b,r,mat){const start=new T.Vector3(...a),end=new T.Vector3(...b),delta=end.clone().sub(start);const mid=start.clone().add(end).multiplyScalar(.5);const o=cyl(mid.x,mid.y,mid.z,r,r*.85,delta.length(),mat);o.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),delta.normalize());return o;}
 if(name==='robotdog'){
  box(0,.4,0,.75,.48,1.65,white,.17);box(0,.18,0,.62,.22,1.45,dark,.08);
  box(0,.45,.79,.64,.31,.18,screen,.09);ball(0,.58,.91,.16,dark);ball(0,.58,1.02,.075,blue);
  box(0,.68,-.12,.46,.09,.85,dark,.04);
  for(let i=0;i<6;i++)box(-.2+i*.08,.732,-.12,.028,.008,.5,white,.004);
  for(const x of [-.49,.49])for(const z of [-.58,.58]){
   ball(x,.29,z,.16,dark);const knee=[x*1.12,-.19,z-.28],foot=[x*1.12,-.82,z+.03];
   link([x,.29,z],knee,.085,white);ball(...knee,.115,dark);link(knee,foot,.055,white);ball(...foot,.085,dark);
   const cap=cyl(x+Math.sign(x)*.1,.29,z,.1,.1,.06,white);cap.rotation.z=Math.PI/2;
  }
 }
 if(name==='humanoid'){
  box(0,.63,0,.69,.79,.37,white,.12);box(0,.68,.2,.5,.52,.045,dark,.08);box(0,.91,.23,.22,.035,.02,blue,.008);
  cyl(0,.13,0,.22,.25,.23,dark);box(0,-.07,0,.59,.28,.38,white,.07);
  cyl(0,1.1,0,.09,.09,.2,dark);box(0,1.35,0,.38,.46,.34,white,.13);box(0,1.38,.17,.32,.28,.06,screen,.1);
  for(const x of [-.1,.1])ball(x,1.39,.21,.025,blue);
  for(const side of [-1,1]){
   const shoulder=[side*.45,.88,0],elbow=[side*.59,.38,.06],hand=[side*.63,.03,.24];
   ball(...shoulder,.13,dark);link(shoulder,elbow,.09,white);ball(...elbow,.095,dark);link(elbow,hand,.075,white);box(hand[0],hand[1]-.05,hand[2],.14,.19,.13,dark,.04);
   const hip=[side*.2,-.2,0],knee=[side*.25,-.79,.12],ankle=[side*.27,-1.36,0];
   ball(...hip,.13,dark);link(hip,knee,.125,white);ball(...knee,.12,dark);link(knee,ankle,.09,white);box(ankle[0],-1.44,.12,.26,.15,.46,dark,.045);
  }
 }
 if(name==='desk'){
  box(0,0,0,2.1,.12,1,wood,.035);for(const x of [-.88,.88])for(const z of [-.35,.35])box(x,-.6,z,.065,1.15,.065,dark,.015);
  box(.25,.57,-.2,1.04,.65,.09,dark,.05);box(.25,.57,-.145,.91,.52,.015,blue,.02);box(.25,.19,-.2,.08,.35,.08,gold,.02);box(.25,.08,-.12,.4,.03,.3,dark,.02);box(.1,.09,.22,.7,.03,.23,ivory,.01);
 }
 if(name==='officechair'){
  box(0,0,0,1,.2,.95,sage,.12);box(0,.55,-.4,1,.95,.16,sage,.12);cyl(0,-.4,0,.06,.07,.65,gold);
  for(const x of [-.58,.58]){box(x,.25,0,.1,.09,.75,dark,.04);box(x,.1,-.15,.05,.35,.05,gold,.01);}
  for(let i=0;i<5;i++){const a=i*Math.PI*2/5,x=Math.cos(a)*.55,z=Math.sin(a)*.55;link([0,-.72,0],[x,-.78,z],.035,dark);ball(x,-.84,z,.07,dark);}
 }
 if(name==='robot'){
  box(0,-.22,0,.94,1.05,.68,white,.22);box(0,.6,0,1.24,.85,.8,white,.24);box(0,.62,.405,.98,.52,.06,screen,.13);
  for(const x of [-.25,.25]){const e=ball(x,.65,.45,.085,blue);e.scale.set(1,1.25,.35);}
  box(0,.45,.455,.18,.025,.015,blue,.01);
  cyl(0,1.11,0,.025,.025,.22,gold);ball(0,1.25,0,.085,sage);
  for(const x of [-.7,.7]){ball(x,-.03,0,.16,gold);const arm=box(x,-.3,0,.22,.5,.28,white,.1);arm.rotation.z=x*.35;ball(x*1.1,-.57,0,.13,dark);}
  for(const x of [-.27,.27]){box(x,-.86,0,.25,.38,.3,dark,.06);box(x,-1.06,.1,.4,.22,.57,white,.09);}
  cyl(0,-.14,.365,.14,.14,.025,gold).rotation.x=Math.PI/2;
  box(0,-.39,.35,.3,.045,.025,sage,.01);
 }
 // Manufacturing details make silhouettes read as products rather than solid primitives.
 if(name==='microwave'){for(let y=0;y<16;y++)for(let x=0;x<25;x++)disc(-.68+x*.037,-.25+y*.034,.56,.006,rubber);for(const y of [-.05,-.29])box(.74,y+.035,.58,.006,.06,.01,ivory,.002);}
 if(name==='washer'){for(let i=0;i<4;i++)box(-.42+i*.09,.64,.635,.045,.014,.006,ivory,.003);box(-.38,.42,.58,.36,.012,.012,rubber,.003);}
 if(name==='fridge'){for(let i=0;i<7;i++)box(-.32+i*.1,-.91,.53,.04,.08,.01,rubber,.006);for(const y of [.64,-.2]){box(-.29,y+.17,.55,.08,.04,.08,chrome,.01);box(-.29,y-.17,.55,.08,.04,.08,chrome,.01);}}
 if(name==='oven'){for(const x of [-.32,.32])for(const z of [-.25,.25]){ring(x,.73,z,.145,.018,rubber,'y');box(x,.75,z,.42,.025,.025,chrome,.006);box(x,.75,z,.025,.025,.42,chrome,.006);}}
 if(name==='shower'){for(let i=0;i<5;i++)for(let j=0;j<5;j++){if((i-2)**2+(j-2)**2<6)cyl(.14+(i-2)*.075,.918,.16+(j-2)*.075,.008,.008,.012,chrome);}box(0,-.93,.15,.22,.008,.22,chrome,.01);for(let i=0;i<6;i++)box(-.08+i*.032,-.923,.15,.008,.005,.18,rubber,.001);}
 if(name==='sink'||name==='bathtub'){const x=name==='sink'?0:-.97,y=name==='sink'?.91:.78,z=name==='sink'?-.15:-.25;tube([[x,y-.18,z-.15],[x,y,z-.15],[x,y+.015,z+.08],[x,y-.07,z+.15]],.028,chrome);}
 if(name==='sofa'||name==='chair'||name==='officechair'){
  const w=name==='sofa'?2.1:1.03,z=name==='chair'?.57:name==='sofa'?.47:.46,y=name==='sofa'?-.03:name==='chair'?.07:.03;
  tube([[-w/2,y,z],[0,y-.007,z+.012],[w/2,y,z]],.008,ivory);
  if(name==='sofa')for(const x of [-.57,.57]){tube([[x-.23,.18,-.125],[x,.15,-.115],[x+.23,.18,-.125]],.006,wood);}
 }
 if(name==='bed'){for(const x of [-.97,.97])tube([[x,.12,-.15],[x,.14,.6],[x,.08,1.15],[x,-.16,1.3]],.012,ivory);for(const x of [-.5,.5])tube([[x-.36,.17,-.52],[x,.15,-.51],[x+.36,.17,-.52]],.007,wood);}
 if(name==='stool')ring(0,.27,0,.69,.008,ivory,'y');
 if(name==='cabinet'||name==='shelf'){const w=name==='cabinet'?.93:.67;for(const x of [-w,w])for(const y of [-.4,.4])screw(x,y,name==='cabinet'?.48:.33,.012);}
 if(name==='desk'){for(let y=0;y<4;y++)for(let x=0;x<11;x++)box(-.2+x*.054,.11,.13+y*.045,.04,.012,.03,dark,.003);ball(.64,.1,.25,.055,white).scale.set(1,.5,1.5);}
 if(name==='robotdog'){for(const x of [-.28,.28])for(const z of [-.57,.57]){const o=cyl(x,.647,z,.023,.023,.012,chrome);screw(x,.4,.89,.014);}for(const x of [-.49,.49])for(const z of [-.58,.58]){const cap=cyl(x+Math.sign(x)*.14,.29,z,.065,.065,.02,chrome);cap.rotation.z=Math.PI/2;}ring(0,.58,1.075,.08,.012,chrome);}
 if(name==='robot'||name==='humanoid'){for(const side of [-1,1]){const x=side*(name==='robot'?.36:.23);for(const y of name==='robot'?[-.5,.1]:[.44,.9])screw(x,y,name==='robot'?.35:.23,.015);}if(name==='humanoid'){for(let i=0;i<7;i++)box(-.18+i*.06,.45,.23,.024,.11,.012,rubber,.004);for(const side of [-1,1])for(let i=0;i<3;i++)box(side*.63+(i-1)*.035,-.16,.24,.025,.16,.055,rubber,.012);}}
 if(name==='speaker')for(const x of [-.34,.34])for(const y of [-.58,.58])screw(x,y,.41,.018);
 if(name==='plant'){for(let i=0;i<7;i++){const a=i*2.4,x=Math.cos(a)*.35,z=Math.sin(a)*.35,h=.5+i*.13;tube([[x-.1,h-.32,z],[x,h-.31,z],[x+.18,h-.34,z]],.006,dark);}ring(0,-.32,0,.37,.025,wood,'y');}
 if(name==='vase')ring(0,.7,0,.14,.025,gold,'y');
 if(name==='lamp'){for(let i=0;i<32;i++){const a=i*Math.PI/16;tube([[Math.cos(a)*.35,1.39,Math.sin(a)*.35],[Math.cos(a)*.68,.69,Math.sin(a)*.68]],.003,ivory);}}
 const bounds=new T.Box3().setFromObject(group),center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3());group.position.sub(center);
 camera.position.set(1,.75,1.3).normalize().multiplyScalar(Math.max(size.x,size.y,size.z)*2.9);camera.lookAt(0,0,0);renderer.render(scene,camera);
 const data=renderer.domElement.toDataURL('image/png');group.traverse(o=>{if(o.isMesh)o.geometry.dispose();});new Set([ivory,sage,wood,dark,gold,white,screen,blue,chrome,rubber,glass]).forEach(m=>m.dispose());textures.forEach(t=>t.dispose());environment.dispose();renderer.dispose();return data;
}
