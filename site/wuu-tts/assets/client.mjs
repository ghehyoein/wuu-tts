// Each model has its own release payload. Switching drops the previous worker's
// memory; static downloads stay in this browser's cache.
let reader, active, nextId=0;
const requests = new Map();
let ready;

function closeWorker(){
    if(reader)reader.terminate();
    for(const {reject} of requests.values())reject(Error('Model changed'));
    requests.clear();
    reader=null;
}
function send(message){
    return new Promise((resolve,reject)=>{
        const id=++nextId;
        requests.set(id,{resolve,reject});
        reader.postMessage({...message,id});
    });
}
export function loadModel(model){
    if(reader && active===model)return ready;
    closeWorker();
    active=model;
    reader=new Worker(new URL('./reader-worker.js',import.meta.url));
    const thisReader=reader;
    reader.onmessage=({data})=>{
        if(thisReader!==reader)return;
        if(data.progress){
            window.dispatchEvent(new CustomEvent('wuu-model-progress',{detail:{model,...data.progress}}));
            return;
        }
        const pending=requests.get(data.id);
        if(!pending)return;
        requests.delete(data.id);
        pending.resolve(data);
    };
    reader.onerror=()=>{if(reader===thisReader)closeWorker()};
    ready=send({action:'prepare',model}).then(result=>{
        if(result.status!==200)throw Error(result.error);
        return result;
    }).catch(error=>{
        if(reader===thisReader)closeWorker();
        throw error;
    });
    return ready;
}
export async function speak(model,mode,input,selections){
    await loadModel(model);
    const result=await send({action:'generate',mode,input,selections});
    if(result.wav)return new Response(result.wav,{headers:{'Content-Type':'audio/wav'}});
    return new Response(JSON.stringify(result.choice||{error:result.error}),{
        status:result.status,headers:{'Content-Type':'application/json'}});
}
