import * as ort from './ort/ort.wasm.min.mjs';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(2,navigator.hardwareConcurrency||1) : 1;
ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
const models=new Map();
const element={float32:Float32Array,float64:Float64Array,int64:BigInt64Array,int32:Int32Array,uint8:Uint8Array,bool:Uint8Array};
const encoder=new TextEncoder();
async function graphBytes(model){
    const bytes=new Uint8Array(model.bytes);
    let offset=0;
    for(const piece of model.parts){
        const url=new URL('./weights/'+piece.name,import.meta.url);
        let response;
        for(let attempt=0;attempt<3;attempt++){
            try{response=await fetch(url);break}catch(e){
                if(attempt===2)throw e;
                await new Promise(resolve=>setTimeout(resolve,300*(attempt+1)));
            }
        }
        if(!response.ok)throw Error('Model download failed');
        const part=new Uint8Array(await response.arrayBuffer());
        const sha=new Uint8Array(await crypto.subtle.digest('SHA-256',part));
        if(Array.from(sha,b=>b.toString(16).padStart(2,'0')).join('')!==piece.sha256)throw Error('Model checksum mismatch');
        bytes.set(part,offset);offset+=part.length;
        self.postMessage({loaded:part.length});
    }
    if(offset!==bytes.length)throw Error('Incomplete graph');
    return bytes;
}
self.onmessage=async({data})=>{
    if(data.init){
        try{
            for(const [name,model] of Object.entries(data.init)){
                models.set(name,await ort.InferenceSession.create(await graphBytes(model),{executionProviders:['wasm']}));
            }
            self.postMessage({ready:true});
        }catch(e){self.postMessage({error:String(e.message||e)})}
        return;
    }
    const state=new Int32Array(data.shared,0,4);
    const header=new Uint8Array(data.shared,16,4096);
    try{
        const feed={};
        for(const [key,t] of Object.entries(data.inputs)){
            // Owned JS buffers have an aligned offset even when Python's memory does not.
            const buf=t.data.slice();
            feed[key]=new ort.Tensor(t.type,new element[t.type](buf.buffer),t.dims);
        }
        const net=models.get(data.name);
        const names=data.outputs||net.outputNames;
        const result=await net.run(feed,names);
        const entries=[];
        let offset=0;
        const payload=new Uint8Array(data.shared,4112);
        for(const key of names){
            const t=result[key], arr=t.data;
            const bytes=new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);
            payload.set(bytes,offset);
            entries.push({dims:t.dims,type:t.type,start:offset,bytes:bytes.length});offset+=bytes.length;
            t.dispose();
        }
        const meta=encoder.encode(JSON.stringify(entries));
        header.set(meta);state[1]=meta.length;state[0]=1;
    }catch(e){
        const message=encoder.encode(String(e.message||e)).subarray(0,4096);
        header.set(message);state[1]=message.length;state[0]=-1;
    }finally{Atomics.notify(state,0)}
};
