"""Launch the project kernel through the CUDA driver on PyTorch's current stream."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch

def check(status):
    if status:
        raise RuntimeError(f"CUDA driver or NVRTC returned {status}")

@lru_cache(maxsize=1)
def compile_kernel():
    lib = Path(torch.__file__).parent/"lib"
    compiler = ct.WinDLL(str(lib/"nvrtc64_120_0.dll"))
    driver = ct.WinDLL("nvcuda.dll")
    program = ct.c_void_p()
    source = Path(__file__).with_name("lookup.cu").read_bytes()
    check(compiler.nvrtcCreateProgram(ct.byref(program),source,b"lookup.cu",0,None,None))
    try:
        major, minor = torch.cuda.get_device_capability()
        flags = (ct.c_char_p*1)(f"--gpu-architecture=sm_{major}{minor}".encode())
        if compiler.nvrtcCompileProgram(program,1,flags):
            size = ct.c_size_t()
            check(compiler.nvrtcGetProgramLogSize(program,ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(compiler.nvrtcGetProgramLog(program,log))
            raise RuntimeError(log.value.decode())
        size = ct.c_size_t()
        check(compiler.nvrtcGetCUBINSize(program,ct.byref(size)))
        binary = ct.create_string_buffer(size.value)
        check(compiler.nvrtcGetCUBIN(program,binary))
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))
    module, function = ct.c_void_p(),ct.c_void_p()
    check(driver.cuModuleLoadData(ct.byref(module),binary))
    check(driver.cuModuleGetFunction(ct.byref(function),module,b"lookup"))
    return driver,function

class Resident:
    def __init__(self, index):
        self.vocab = index.vocab
        self.depth = index.depth
        if not 0 <= self.depth <= 8 or self.vocab not in (256,4096):
            raise ValueError("Supported depths 0..8 and vocabularies 256 or 4096")
        self.mask = len(index.slots)-1
        self.arrays = [torch.as_tensor(a,device="cuda") for a in index.arrays()]
        self.driver,self.kernel = compile_kernel()

    def __call__(self,y,offsets):
        if any(a.dtype!=torch.int32 or not a.is_cuda or a.ndim!=1 or
               not a.is_contiguous() for a in (y,offsets)) or len(y)!=len(offsets):
            raise ValueError("Expected contiguous int32 CUDA vectors")
        out = torch.empty((len(y),self.vocab),device="cuda")
        stats = torch.empty((len(y),3),device="cuda",dtype=torch.int32)
        args = [ct.c_void_p(a.data_ptr()) for a in [y,offsets,*self.arrays,out,stats]]
        args.extend(ct.c_int(v) for v in (self.mask,self.vocab,self.depth))
        params = (ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        if len(y):
            check(self.driver.cuLaunchKernel(self.kernel,len(y),1,1,256,1,1,
                                            4*self.vocab,stream,params,None))
        return out,stats
