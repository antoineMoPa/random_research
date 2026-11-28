window.MaterialAnalysis = (() => {
  const $=id=>document.getElementById(id),core=window.MetalAnalysisCore;
  function crop(source,canvas,fraction,cx=.5,cy=.5){
    const width=source.naturalWidth||source.width,height=source.naturalHeight||source.height;
    const edge=Math.min(width,height)*fraction,x=(width-edge)*cx,y=(height-edge)*cy;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.clearRect(0,0,128,128);ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';ctx.drawImage(source,x,y,edge,edge,0,0,128,128);
    return {pixels:ctx.getImageData(0,0,128,128).data,region:{x,y,width:edge,height:edge,sourceWidth:width,sourceHeight:height}};
  }
  function chart(canvas,series,{xLabel,log=false,xMax=1,yLabel='fraction'}){
    const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height,left=52,right=w-16,top=15,bottom=h-37;
    ctx.fillStyle='#f2efe9';ctx.fillRect(0,0,w,h);ctx.font='11px system-ui';
    const all=series.flatMap(s=>s.values).filter(Number.isFinite),max=Math.max(1e-12,...all),floor=Math.max(max*1e-6,1e-15);
    const minLog=Math.log10(floor),maxLog=Math.log10(Math.max(max,floor*10));
    function mapY(v){return log?bottom-(Math.log10(Math.max(floor,v))-minLog)/(maxLog-minLog)*(bottom-top):bottom-v/max*(bottom-top);}
    for(let i=0;i<=4;i++){
      const y=top+(bottom-top)*i/4;ctx.strokeStyle='#ddd7cc';ctx.lineWidth=1;ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
      ctx.fillStyle='#837b6d';ctx.textAlign='right';const value=log?Math.pow(10,maxLog-(maxLog-minLog)*i/4):max*(1-i/4);ctx.fillText(log?value.toExponential(0):value.toFixed(2),left-6,y+3);
    }
    for(const seriesItem of series){ctx.strokeStyle=seriesItem.color;ctx.lineWidth=1.8;ctx.setLineDash(seriesItem.dashed?[5,4]:[]);ctx.beginPath();seriesItem.values.forEach((v,i)=>{const x=left+i/Math.max(1,seriesItem.values.length-1)*(right-left),y=mapY(v);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();}
    ctx.setLineDash([]);ctx.fillStyle='#716959';ctx.textAlign='left';ctx.fillText('0',left,bottom+15);ctx.textAlign='right';ctx.fillText(String(xMax),right,bottom+15);ctx.textAlign='center';ctx.fillText(xLabel,(left+right)/2,h-6);ctx.textAlign='left';ctx.fillText(yLabel,left+5,top+12);
  }
  function spectrumImage(canvas,power,maximum){
    const ctx=canvas.getContext('2d'),image=ctx.createImageData(128,128),top=Math.log10(Math.max(maximum,1e-12)),bottom=top-6;
    for(let i=0;i<power.length;i++){
      const v=Math.max(0,Math.min(1,(Math.log10(Math.max(power[i],1e-30))-bottom)/6));
      image.data[i*4]=Math.round(20+235*Math.pow(v,.75));image.data[i*4+1]=Math.round(25+180*v*v);image.data[i*4+2]=Math.round(39+87*v);image.data[i*4+3]=255;
    }
    ctx.putImageData(image,0,0);
  }
  function download(name,data,type){const url=URL.createObjectURL(new Blob([data],{type})),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function create({render,swatch,reference,getState}){
    let pending=null,latest=null;
    const viewColors=['#455d6b','#a56b36'];
    function arrayText(){if(latest)$('analysis-arrays').value=JSON.stringify(latest,null,2);}
    function update(){
      if(!reference.complete||!reference.naturalWidth||!render.width)return null;
      try{
        const source=$('analysis-source').value==='swatch'?swatch:render;
        const a=crop(source,$('crop-render'),Number($('render-crop').value));
        const b=crop(reference,$('crop-reference'),Number($('reference-crop').value),Number($('reference-x').value),Number($('reference-y').value));
        const results=[core.analyzeRGBA(a.pixels),core.analyzeRGBA(b.pixels)];
        latest={schema:'metal-analysis/v2',createdAt:new Date().toISOString(),settings:getState(),source:$('analysis-source').value,referenceName:$('reference-name').textContent,crops:{render:a.region,reference:b.region},render:results[0],reference:results[1]};
        window.metalAnalysis=latest;
        const maximum=Math.max(...results[0].fft.power,...results[1].fft.power);
        spectrumImage($('fft-render'),results[0].fft.power,maximum);spectrumImage($('fft-reference'),results[1].fft.power,maximum);
        $('fft-scale').textContent='FFT images share a six-decade log-power scale, '+(maximum*1e-6).toExponential(2)+' to '+maximum.toExponential(2)+'. DC is centered; bright directions are perpendicular to repeated grooves. Transparent pixels are excluded from histograms and filled with the crop mean for FFT.';
        const pair=selector=>results.map((r,i)=>({values:selector(r),color:viewColors[i],dashed:i===1}));
        chart($('radial-chart'),pair(r=>r.fft.radialMeanPower),{xLabel:'cycles per sampled pixel',xMax:.5,log:true,yLabel:'mean power'});
        chart($('direction-chart'),pair(r=>r.fft.directionFraction),{xLabel:'frequency direction, degrees (bin centers)',xMax:180});
        const rgb=[];for(let i=0;i<2;i++)for(const [key,color] of [['r','#af4941'],['g','#52754f'],['b','#447ba0']])rgb.push({values:results[i].histograms[key].fraction,color,dashed:i===1});
        chart($('rgb-chart'),rgb,{xLabel:'display sRGB value',xMax:1});
        chart($('intensity-chart'),pair(r=>r.histograms.intensity.fraction),{xLabel:'linear luminance',xMax:1});
        chart($('saturation-chart'),pair(r=>r.histograms.saturation.fraction),{xLabel:'HSV saturation',xMax:1});
        const rows=[['Mean intensity',...results.map(r=>r.stats.intensity.mean)],['Intensity std. dev.',...results.map(r=>r.stats.intensity.std)],['Intensity P05',...results.map(r=>r.stats.intensity.p05)],['Intensity P95',...results.map(r=>r.stats.intensity.p95)],['Mean saturation',...results.map(r=>r.stats.saturation.mean)],['Valid pixels',...results.map(r=>r.validPixels)]];
        $('analysis-summary').innerHTML='<table><thead><tr><th>Measure</th><th>Render</th><th>Reference</th></tr></thead><tbody>'+rows.map(row=>'<tr><td>'+row[0]+'</td><td>'+row[1].toFixed(row[0]==='Valid pixels'?0:4)+'</td><td>'+row[2].toFixed(row[0]==='Valid pixels'?0:4)+'</td></tr>').join('')+'</tbody></table>';
        const aStats=results[0].stats,bStats=results[1].stats;
        const intensityRatio=aStats.intensity.mean/Math.max(.000001,bStats.intensity.mean);
        const contrastRatio=aStats.intensity.std/Math.max(.000001,bStats.intensity.std);
        const direction=result=>result.fft.directionDegrees[result.fft.directionFraction.indexOf(Math.max(...result.fft.directionFraction))];
        const highFrequencyShare=result=>{let high=0,total=0;for(let y=0;y<128;y++)for(let x=0;x<128;x++){const radius=Math.hypot(x-64,y-64),power=result.fft.power[y*128+x];if(radius>=2&&radius<=64){total+=power;if(radius>=16)high+=power;}}return total?high/total:0;};
        const coverage=results[1].validPixels/(128*128);
        $('comparison-findings').textContent='The selected render crop has '+intensityRatio.toFixed(2)+'× the reference’s mean luminance and '+contrastRatio.toFixed(2)+'× its intensity variation. High-frequency energy is '+(100*highFrequencyShare(results[0])).toFixed(1)+'% versus '+(100*highFrequencyShare(results[1])).toFixed(1)+'%. Strongest frequency directions: '+direction(results[0]).toFixed(1)+'° versus '+direction(results[1]).toFixed(1)+'°.'+(coverage<.98?' The reference crop includes transparency; move or shrink it to isolate the metal before judging texture.':'');
        if($('analysis-arrays').closest('details').open)arrayText();
        return latest;
      }catch(error){$('analysis-summary').textContent='Analysis failed: '+error.message;console.error(error);return null;}
    }
    function queue(){clearTimeout(pending);pending=setTimeout(update,180);}
    for(const id of ['analysis-source','render-crop','reference-crop','reference-x','reference-y'])$(id).addEventListener('input',()=>{updateLabels();queue();});
    function updateLabels(){for(const id of ['render-crop','reference-crop'])$(id+'-value').textContent=Math.round(Number($(id).value)*100)+'%';}
    $('analysis-run').addEventListener('click',update);
    $('analysis-download').addEventListener('click',()=>{const result=update();if(result)download('metal-analysis.json',JSON.stringify(result,null,2),'application/json');});
    $('analysis-arrays').closest('details').addEventListener('toggle',()=>{if($('analysis-arrays').closest('details').open)arrayText();});
    reference.addEventListener('load',queue);updateLabels();
    return {update,queue,getSnapshot:()=>latest};
  }
  return {create,download};
})();
