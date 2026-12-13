const store='wuu-local-20261207-a';
const shell='/wuu-tts';
self.addEventListener('install',event=>{
    event.waitUntil((async()=>{
        const cache=await caches.open(store);
        await self.skipWaiting(); await cache.addAll([new Request(shell,{cache:'reload'}),'/wuu-tts/assets/client.mjs']);
    })());
});
self.addEventListener('activate',event=>{
    event.waitUntil((async()=>{
        await self.clients.claim();
        for(const name of await caches.keys()){
            if(name.startsWith('wuu-local-') && name!==store)await caches.delete(name);
        }
    })());
});
self.addEventListener('fetch',event=>{
    const url=new URL(event.request.url);
    if(event.request.method!=='GET' || url.origin!==location.origin ||
       (url.pathname!==shell && !url.pathname.startsWith('/wuu-tts/assets/')))return;
    event.respondWith((async()=>{
        const cache=await caches.open(store);
        const key=url.pathname===shell?shell:event.request;
        const hit=await cache.match(key);
        if(hit)return hit;
        const response=await fetch(event.request);
        if(response.ok && response.status===200){
            try{
                await cache.put(key,response.clone());
            }catch(error){
                const clients=await self.clients.matchAll({type:'window'});
                for(const client of clients)client.postMessage({type:'wuu-cache-error',reason:error.name});
            }
        }
        return response;
    })());
});
