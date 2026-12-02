"""Params / GFLOPs / latency for efficiency tables."""

from __future__ import annotations 

import copy 
import json 
import time 
from pathlib import Path 
from typing import Any ,Dict ,Optional ,Sequence ,Tuple ,Union 

import torch 
import torch .nn as nn 

SizeHW =Union [int ,Sequence [int ]]


def _as_hw (size :SizeHW )->Tuple [int ,int ]:
    if isinstance (size ,int ):
        return int (size ),int (size )
    if len (size )!=2 :
        raise ValueError (f"input_size must be int or [H,W], got {size }")
    return int (size [0 ]),int (size [1 ])


def count_params (model :nn .Module )->Dict [str ,float ]:
    total =sum (int (p .numel ())for p in model .parameters ())
    trainable =sum (int (p .numel ())for p in model .parameters ()if p .requires_grad )
    return {
    "params":float (total ),
    "params_trainable":float (trainable ),
    "params_M":total /1.0e6 ,
    "params_trainable_M":trainable /1.0e6 ,
    }


def _conv2d_flops (module :nn .Conv2d ,output :torch .Tensor )->int :
# MACs ≈ kernel * in_c/groups * out_pixels * out_c; FLOPs ≈ 2 * MACs
    out_b ,out_c ,out_h ,out_w =output .shape 
    k_h ,k_w =module .kernel_size 
    in_c =module .in_channels 
    groups =module .groups 
    macs =out_b *out_h *out_w *out_c *(in_c //groups )*k_h *k_w 
    if module .bias is not None :
        macs +=out_b *out_h *out_w *out_c 
    return int (2 *macs )


def _linear_flops (module :nn .Linear ,input_tensor :torch .Tensor ,output :torch .Tensor )->int :
# input: [..., in], output: [..., out]
    macs =int (output .numel ()*module .in_features )
    if module .bias is not None :
        macs +=int (output .numel ())
    return int (2 *macs )


def count_gflops_hooks (
model :nn .Module ,
example :torch .Tensor ,
)->Dict [str ,float ]:
    """Estimate GFLOPs from Conv2d / Linear hooks (FFT/custom ops omitted)."""
    total ={"flops":0 }

    def conv_hook (module :nn .Conv2d ,_inp ,out ):
        total ["flops"]+=_conv2d_flops (module ,out )

    def linear_hook (module :nn .Linear ,inp ,out ):
        x =inp [0 ]if isinstance (inp ,tuple )else inp 
        total ["flops"]+=_linear_flops (module ,x ,out )

    handles =[]
    for m in model .modules ():
        if isinstance (m ,nn .Conv2d ):
            handles .append (m .register_forward_hook (conv_hook ))
        elif isinstance (m ,nn .Linear ):
            handles .append (m .register_forward_hook (linear_hook ))

    was_training =model .training 
    model .eval ()
    with torch .no_grad ():
        _ =model (example )
    if was_training :
        model .train ()

    for h in handles :
        h .remove ()

    flops =float (total ["flops"])
    return {
    "flops":flops ,
    "gflops":flops /1.0e9 ,
    "gflops_method":"conv_linear_hooks",
    "gflops_note":"Conv2d/Linear only; FFT/DWT/grid ops not counted",
    }


def count_gflops_profiler (
model :nn .Module ,
example :torch .Tensor ,
)->Optional [Dict [str ,float ]]:
    """Prefer torch.profiler FLOPs when available."""
    try :
        from torch .profiler import ProfilerActivity ,profile 
    except Exception :
        return None 

    activities =[ProfilerActivity .CPU ]
    if example .is_cuda :
        activities .append (ProfilerActivity .CUDA )

    was_training =model .training 
    model .eval ()
    try :
        with torch .no_grad ():
            with profile (activities =activities ,with_flops =True ,record_shapes =False )as prof :
                _ =model (example )
        flops =0.0 
        for evt in prof .key_averages ():
            if getattr (evt ,"flops",None ):
                flops +=float (evt .flops )
        if flops <=0 :
            return None 
        return {
        "flops":flops ,
        "gflops":flops /1.0e9 ,
        "gflops_method":"torch_profiler",
        }
    except Exception :
        return None 
    finally :
        if was_training :
            model .train ()


def measure_latency (
model :nn .Module ,
example :torch .Tensor ,
*,
warmup :int =20 ,
iters :int =50 ,
)->Dict [str ,float ]:
    """Forward latency (ms). Synchronizes CUDA when needed."""
    was_training =model .training 
    model .eval ()
    device =example .device 
    use_cuda =device .type =="cuda"

    def _sync ():
        if use_cuda :
            torch .cuda .synchronize (device )

    with torch .no_grad ():
        for _ in range (max (0 ,int (warmup ))):
            _ =model (example )
        _sync ()
        times =[]
        for _ in range (max (1 ,int (iters ))):
            _sync ()
            t0 =time .perf_counter ()
            _ =model (example )
            _sync ()
            times .append ((time .perf_counter ()-t0 )*1000.0 )

    if was_training :
        model .train ()

    times_t =torch .tensor (times ,dtype =torch .float64 )
    return {
    "latency_ms_mean":float (times_t .mean ()),
    "latency_ms_std":float (times_t .std (unbiased =False )),
    "latency_ms_median":float (times_t .median ()),
    "latency_warmup":float (warmup ),
    "latency_iters":float (iters ),
    "latency_batch_size":float (example .shape [0 ]),
    "latency_input_h":float (example .shape [-2 ]),
    "latency_input_w":float (example .shape [-1 ]),
    }


@torch .no_grad ()
def measure_efficiency (
model :nn .Module ,
*,
device :torch .device ,
input_size :SizeHW =256 ,
batch_size :int =1 ,
in_channels :int =6 ,
warmup :int =20 ,
iters :int =50 ,
measure_deploy :bool =True ,
)->Dict [str ,Any ]:
    """Collect params / GFLOPs / latency for the current model."""
    h ,w =_as_hw (input_size )
    example =torch .randn (int (batch_size ),int (in_channels ),h ,w ,device =device )

    out :Dict [str ,Any ]={
    "device":str (device ),
    "input_shape":[int (batch_size ),int (in_channels ),h ,w ],
    }
    out .update (count_params (model ))

    gflops =count_gflops_profiler (model ,example )
    if gflops is None :
        gflops =count_gflops_hooks (model ,example )
    out .update (gflops )

    lat =measure_latency (model ,example ,warmup =warmup ,iters =iters )
    out .update (lat )
    out ["latency_ms"]=lat ["latency_ms_mean"]

    if measure_deploy and hasattr (model ,"switch_to_deploy"):
        try :
            deploy =copy .deepcopy (model ).to (device )
            deploy .eval ()
            deploy .switch_to_deploy ()
            dlat =measure_latency (deploy ,example ,warmup =max (5 ,warmup //2 ),iters =max (10 ,iters //2 ))
            out ["latency_deploy_ms_mean"]=dlat ["latency_ms_mean"]
            out ["latency_deploy_ms_median"]=dlat ["latency_ms_median"]
            out ["params_deploy_M"]=count_params (deploy )["params_M"]
        except Exception as exc :
            out ["latency_deploy_error"]=str (exc )

    return out 


def save_efficiency_json (stats :Dict [str ,Any ],path :Path )->Path :
    path =Path (path )
    path .parent .mkdir (parents =True ,exist_ok =True )
    serializable ={}
    for k ,v in stats .items ():
        if isinstance (v ,(float ,int ,str ,bool ))or v is None :
            serializable [k ]=v 
        else :
            serializable [k ]=str (v )
    path .write_text (json .dumps (serializable ,indent =2 ),encoding ="utf-8")
    return path 


def format_efficiency_line (stats :Dict [str ,Any ])->str :
    parts =[
    f"params={stats .get ('params_M',float ('nan')):.2f}M",
    f"gflops={stats .get ('gflops',float ('nan')):.2f}",
    f"latency={stats .get ('latency_ms',float ('nan')):.2f}ms",
    ]
    if "latency_deploy_ms_mean"in stats :
        parts .append (f"latency_deploy={stats ['latency_deploy_ms_mean']:.2f}ms")
    method =stats .get ("gflops_method")
    if method :
        parts .append (f"gflops_via={method }")
    return " ".join (parts )
