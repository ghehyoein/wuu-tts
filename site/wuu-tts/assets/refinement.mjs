let praat, graphIndex, graphBytesRead=0, graphBytesTotal=0;
const owners=new Map();
const decoder=new TextDecoder();
function runGraph(name,inputs,outputs){
    const worker=owners.get(name);
    if(!worker)throw Error('Unknown model '+name);
    const shared=new SharedArrayBuffer(4112+16*1024*1024);
    const control=new Int32Array(shared,0,4);
    worker.postMessage({name,inputs,outputs,shared});
    if(Atomics.wait(control,0,0,180000)==='timed-out')throw Error('On-device inference timed out');
    const message=decoder.decode(new Uint8Array(shared,16,control[1]).slice());
    if(control[0]!==1)throw Error('Inference '+name+': '+message);
    return JSON.parse(message).map(t=>({...t,data:new Uint8Array(shared,4112+t.start,t.bytes).slice()}));
}
async function prepareGroup(group){
    const w=new Worker(new URL('./graph-worker.mjs',import.meta.url),{type:'module'});
    await new Promise((resolve,reject)=>{
        w.onerror=e=>reject(Error(e.message));
        w.onmessage=({data})=>{
            if(data.loaded){
                graphBytesRead+=data.loaded;
                self.postMessage({progress:{loaded:graphBytesRead,total:graphBytesTotal}});
                return;
            }
            data.ready?resolve():reject(Error(data.error));
        };
        w.postMessage({init:Object.fromEntries(group.map(name=>[name,graphIndex[name]]))});
    });
    for(const name of group)owners.set(name,w);
}
function inspectPitch(wav){
    const sound=praat.readAudio(wav);
    const p=praat.call(sound,'To Pitch (ac)',.01,75,15,'no',.03,.45,.01,.35,.14,550);
    const n=p.getNumberOfFrames(),step=p.getTimeStep(),first=p.getTimeFromFrameNumber(1);
    const f=new Float64Array(n);
    for(let i=0;i<n;i++){const value=p.getValueInFrame(i+1,'Hertz');f[i]=Number.isFinite(value)?value:0}
    return {id:sound.id,first,step,hz:f};
}
function resynth(id,t,f){
    const script=['selectObject: '+id,'m = To Manipulation: 0.01, 75, 550','tier = Extract pitch tier',
        'Remove points between: 0, 100000'];
    for(let i=0;i<t.length;i++)script.push('Add point: '+Number(t[i])+', '+Number(f[i]));
    script.push('selectObject: m','plusObject: tier','Replace pitch tier','selectObject: m',
        'Get resynthesis (overlap-add)','Save as 24-bit WAV file: "/tmp/registered.wav"');
    praat.run(script.join('\n')+'\n');
    const bytes=praat.getFile('/tmp/registered.wav').slice();praat.FS.unlink('/tmp/registered.wav');
    return bytes;
}
export async function prepareRefinement(py,base){
    if(!self.crossOriginIsolated)throw Error('Local model 2.0 requires cross-origin isolation');
    const load=async path=>{
        const r=await fetch(new URL(path,base));
        if(!r.ok)throw Error('Missing '+path);
        return r;
    };
    graphIndex=await (await load('graphs.json')).json();
    graphBytesTotal=Object.values(graphIndex).reduce((n,g)=>n+g.bytes,0);
    for(const names of [['IPA2Tract-Lite','Tract2Vox-Lite','SwiftF0','encoder','length'],['field'],['vocoder']]){
        await prepareGroup(names);
    }
    const {createPraatWasm}=await import('./praat/js/praat-wasm.mjs');
    praat=await createPraatWasm(new URL('./praat/dist/praat.wasm',base));
    py.unpackArchive(new Uint8Array(await (await load('refinement.zip')).arrayBuffer()),'zip',{extractDir:'/reader'});
    py.registerJsModule('device_dsp',{runGraph,inspectPitch,resynth,clearPraat:()=>praat.removeAll()});
    py.globals.set('graph_meta',JSON.stringify(graphIndex));
    py.runPython("import sys, json\nsys.path.insert(0,'/reader/voice')\nimport device_reader\ndevice_reader.prepare(json.loads(graph_meta))");
}
export async function synthesizeRefined(py,plan,renderTimeline){
    py.globals.set('plan_json',JSON.stringify(plan));
    const groups=JSON.parse(py.runPython("device_reader.groups(plan_json)"));
    const chunks=[];
    for(let i=0;i<groups.length;i++){
        const {trace}=renderTimeline(groups[i].cooked);
        py.FS.writeFile('/tmp/timeline.json',trace);
        py.globals.set('group_plan',JSON.stringify(groups[i].plan));
        py.globals.set('first_phrase',i===0);
        py.runPython("device_reader.render(group_plan,first_phrase)");
        chunks.push(py.FS.readFile('/tmp/phrase.pcm'));
        py.FS.unlink('/tmp/phrase.pcm');py.FS.unlink('/tmp/timeline.json');
    }
    const size=chunks.reduce((n,c)=>n+c.length,0);
    const wav=new Uint8Array(44+size),v=new DataView(wav.buffer);
    for(const [p,s] of [[0,'RIFF'],[8,'WAVEfmt '],[36,'data']])wav.set(new TextEncoder().encode(s),p);
    for(const [p,n] of [[4,size+36],[16,16],[24,24000],[28,48000],[40,size]])v.setUint32(p,n,true);
    for(const [p,n] of [[20,1],[22,1],[32,2],[34,16]])v.setUint16(p,n,true);
    let offset=44;for(const chunk of chunks){wav.set(chunk,offset);offset+=chunk.length}
    return wav;
}
