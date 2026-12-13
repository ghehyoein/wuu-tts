// Runs inside the visitor's browser. Only static release assets are fetched.
let python, wasiShim, renderer, version;
const base = new URL('./', self.location.href);
const runtime = new URL('runtime/', base).href;
async function loadFile(name) {
    const r = await fetch(new URL(name, base));
    if (!r.ok) throw Error('Model asset unavailable: ' + name);
    return new Uint8Array(await r.arrayBuffer());
}
async function prepare(model) {
    version = model;
    importScripts(runtime + 'pyodide.js');
    python = await loadPyodide({indexURL:runtime});
    await python.loadPackage(['sqlite3', ...(version === '2.0' ? ['numpy','scipy'] : [])]);
    python.unpackArchive(await loadFile('planner-' + model + '.zip'), 'zip', {extractDir:'/reader'});
    wasiShim = await import('./wasi/index.js');
    renderer = await WebAssembly.compile(await loadFile('timeline-' + model + '.wasm'));
    if (model === '2.0') {
        const {prepareRefinement} = await import('./refinement.mjs');
        await prepareRefinement(python, base);
    }
    python.runPython(`
import sys, json
sys.path.insert(0, '/reader/speech')
import studio
from wu_tts.articulatory_voice import prepare as gesture_plan
def reading(mode, text, selections):
    try:
        plan = studio.explicit(text) if mode == 'ipa' else studio.text_plan(text, json.loads(selections))
        return json.dumps({'plan':plan},ensure_ascii=False)
    except studio.ReadingRequired as issue:
        return json.dumps({'choice':issue.args[0]},ensure_ascii=False)
`);
}
function renderTimeline(plan) {
    const {File,OpenFile,PreopenDirectory,WASI} = wasiShim;
    const input = new File(new TextEncoder().encode(JSON.stringify(plan)));
    const dir = new PreopenDirectory('.', [['plan.json',input]]);
    const sink = () => new OpenFile(new File(new Uint8Array()));
    const wasi = new WASI(['wu-gesture-adapter','plan.json','voice.wav'],[],[sink(),sink(),sink(),dir],{debug:false});
    const instance = new WebAssembly.Instance(renderer,{wasi_snapshot_preview1:wasi.wasiImport});
    if (wasi.start(instance)!==0) throw Error('Articulatory synthesis failed');
    const wav=dir.dir.contents.get('voice.wav')?.data;
    const trace=dir.dir.contents.get('voice.wav.trace.json')?.data;
    if(!trace || (version==='1.0' && !wav))throw Error('Incomplete articulatory output');
    return {wav,trace};
}
self.onmessage = async ({data})=>{
    try{
        if(data.action==='prepare'){
            await prepare(data.model);
            self.postMessage({id:data.id,status:200,state:'ready',model:version});
            return;
        }
        const planFn=python.globals.get('reading');
        let result;
        try{result=JSON.parse(planFn(data.mode,data.input,JSON.stringify(data.selections||{})))}finally{planFn.destroy()}
        if(result.choice){self.postMessage({id:data.id,status:409,choice:result.choice});return}
        let wav;
        if(version==='2.0'){
            const {synthesizeRefined} = await import('./refinement.mjs');
            wav=await synthesizeRefined(python, result.plan, renderTimeline);
        }else{
            python.globals.set('plan_json',JSON.stringify(result.plan));
            const cooked=JSON.parse(python.runPython("json.dumps(gesture_plan(json.loads(plan_json)),ensure_ascii=False)"));
            const raw=renderTimeline(cooked).wav;
            python.FS.writeFile('/tmp/one.wav',raw);
            try{
                python.runPython("from pathlib import Path\nfrom reader_speed import preview_pcm\npreview_pcm(Path('/tmp/one.wav'),Path('/tmp/pcm.wav'))");
                wav=python.FS.readFile('/tmp/pcm.wav');
            }finally{
                for(const name of ['one.wav','pcm.wav']){
                    if(python.FS.analyzePath('/tmp/'+name).exists)python.FS.unlink('/tmp/'+name);
                }
                python.globals.delete('plan_json');
            }
        }
        self.postMessage({id:data.id,status:200,wav},[wav.buffer]);
    }catch(e){
        self.postMessage({id:data.id,status:data.action==='prepare'?503:422,error:String(e.message||e)});
    }
};
