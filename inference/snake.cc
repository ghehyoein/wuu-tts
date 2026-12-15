#include "onnxruntime_c_api.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <new>
#include <mutex>

static void channel(const float* x,float* __restrict y,int n,float a,float b,const float *u,const float *d,float* buf){
  float* pad=buf+4;
  std::fill_n(pad-4,4,x[0]);
  std::copy_n(x,n,pad);
  std::fill_n(pad+n,4,x[n-1]);
  float *v=pad+n+12;
  #pragma omp simd
  for(int i=0;i<n;++i){
    float l=0,r=0;
    for(int k=0;k<6;k++){
      l+=u[2*k+1]*pad[i+2-k];
      r+=u[2*k]*pad[i+3-k];
    }
    v[2*i]=l*2;
    v[2*i+1]=r*2;
  }
  #pragma omp simd
  for(int i=0;i<2*n;++i){
    float s=std::sin(v[i]*a);
    v[i]+=b*(s*s);
  }
  std::fill_n(v-5,5,v[0]);
  std::fill_n(v+2*n,6,v[2*n-1]);
  #pragma omp simd
  for(int i=0;i<n;++i){
    float w=0;
    for(int k=0;k<12;k++) w+=d[k]*v[2*i-5+k];
    y[i]=w;
  }
}
#define SAFE(call) do { if(auto s=(call)) return s; }while(0)
static OrtStatus* compute(void *p,OrtKernelContext* ctx){
 const auto& api=*static_cast<const OrtApi*>(p);
 const float *x[5];int64_t dims[3]={0};
 for(size_t i=0;i<5;i++){
  const OrtValue* val=nullptr;
  SAFE(api.KernelContext_GetInput(ctx,i,&val));
  OrtTensorTypeAndShapeInfo* info=nullptr;
  SAFE(api.GetTensorTypeAndShape(val,&info));
  size_t rank=0,count=0;
  auto err=api.GetDimensionsCount(info,&rank);
  if(!err)err=api.GetTensorShapeElementCount(info,&count);
  if(!err && i==0 && rank==3)err=api.GetDimensions(info,dims,3);
  api.ReleaseTensorTypeAndShapeInfo(info);
  if(err)return err;
  if(dims[0]!=1 || dims[1]<1 || dims[1]>4096 || dims[2]<1 || dims[2]>1000000 ||
     (i && count!=size_t(dims[1])*(i<3?1:12))) return api.CreateStatus(ORT_INVALID_ARGUMENT,"invalid FIR tensor");
  void* ptr=nullptr;
  SAFE(api.GetTensorMutableData(const_cast<OrtValue*>(val),&ptr));
  x[i]=static_cast<float*>(ptr);
 }
 OrtValue* out=nullptr;
 SAFE(api.KernelContext_GetOutput(ctx,0,dims,3,&out));
 void* dest=nullptr;
 SAFE(api.GetTensorMutableData(out,&dest));
 int n=dims[2];
 try {
   thread_local std::vector<float> tmp;
   tmp.resize(3*n+32);
   for(int i=0;i<dims[1];i++)
      channel(x[0]+size_t(i)*n,static_cast<float*>(dest)+size_t(i)*n,n,x[1][i],x[2][i],x[3]+12*i,x[4]+12*i,tmp.data());
 }catch(...){return api.CreateStatus(ORT_FAIL,"FIR scratch space unavailable");}
 return nullptr;
}
extern "C" OrtStatus* RegisterCustomOps(OrtSessionOptions* opt,const OrtApiBase* base){
 static std::mutex m;
 std::lock_guard<std::mutex> lock(m);
 static OrtCustomOp op{};
 static OrtCustomOpDomain* dom=nullptr;
 auto api=base->GetApi(ORT_API_VERSION);
 if(!dom){
 op.version=ORT_API_VERSION;
 op.GetName=[](const OrtCustomOp*){return "FIRSnake";};
 op.GetExecutionProviderType=[](const OrtCustomOp*)->const char*{return nullptr;};
 op.GetInputType=op.GetOutputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;};
 op.GetInputTypeCount=[](const OrtCustomOp*)->size_t{return 5;};
 op.GetOutputTypeCount=[](const OrtCustomOp*)->size_t{return 1;};
 op.GetInputCharacteristic=op.GetOutputCharacteristic=[](const OrtCustomOp*,size_t){return INPUT_OUTPUT_REQUIRED;};
 op.GetInputMemoryType=[](const OrtCustomOp*,size_t){return OrtMemTypeDefault;};
 op.CreateKernelV2=[](const OrtCustomOp*,const OrtApi* a,const OrtKernelInfo*,void** k)->OrtStatus*{*k=const_cast<OrtApi*>(a);return nullptr;};
 op.KernelDestroy=[](void*){};
 op.KernelComputeV2=compute;
 SAFE(api->CreateCustomOpDomain("sz.v2",&dom));
 SAFE(api->CustomOpDomain_Add(dom,&op));
 }
 return api->AddCustomOpDomain(opt,dom);
}
