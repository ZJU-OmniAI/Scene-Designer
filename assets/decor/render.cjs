/* Run with Playwright installed and the preview server running.
   PREVIEW_URL=http://127.0.0.1:8891 node website/assets/decor/render.cjs */
const {chromium}=require('playwright');
const fs=require('node:fs');
const path=require('node:path');
const names=['stool','robot','cabinet','bed','chair','lamp','table','plant','sofa','shelf','vase','speaker','robotdog','humanoid','desk','officechair','microwave','washer','sink','bathtub','fridge','oven','toilet','shower'];
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome',args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 try{
  const page=await browser.newPage();await page.goto((process.env.PREVIEW_URL||'http://127.0.0.1:8891')+'/#top');
  for(const name of names){
   const data=await page.evaluate(async name=>(await import('/assets/decor/models.js')).renderAsset(name),name);
   fs.writeFileSync(path.join(__dirname,name+'.png'),Buffer.from(data.split(',')[1],'base64'));
   console.log('Rendered',name);
  }
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
