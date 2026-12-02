#!/usr/bin/env python3
"""Prepare datasets under data/data/ (crack900, crack448, pst900, fmb)."""

from __future__ import annotations 

import argparse 
import os 
import shutil 
import subprocess 
import sys 
from pathlib import Path 

_REPO =Path (__file__ ).resolve ().parents [1 ]
_SCRIPTS =Path (__file__ ).resolve ().parent 
DEFAULT_OUT =_REPO /"data"/"data"
DEFAULT_DOWNLOADS =Path (r"D:\data_crack\RGBT\_downloads")
CRACK448_SOURCE =DEFAULT_DOWNLOADS /(
"Asphalt Pavement Crack Detection Based on Convolutional Neural Network and Infrared Thermography"
)


def _log (msg :str )->None :
    print (msg ,flush =True )


def prepare_crack448 (out :Path )->int :
    dst =out /"crack448"
    if dst .is_dir ()and (dst /"1_RGB"/"train").is_dir ():
        _log (f"[crack448] ready: {dst }")
        return 0 
    src =CRACK448_SOURCE 
    if not src .is_dir ():
        _log (f"ERROR: source missing: {src }")
        return 1 
    cmd =[
    sys .executable ,
    str (_SCRIPTS /"prepare_crack448_repo_format.py"),
    "--source",
    str (src ),
    "--output",
    str (dst ),
    ]
    _log ("Running: "+" ".join (cmd ))
    return subprocess .call (cmd )


def prepare_rgbt (name :str ,out :Path ,downloads :Path ,mode :str )->int :
    sys .path .insert (0 ,str (_SCRIPTS ))
    import prepare_rgbt_datasets as prep 

    dst =out /name 
    src =downloads /("PST900"if name =="pst900"else "FMB")
    if prep .layout_ok (dst ):
        _log (f"[{name }] ready: {dst }")
        return 0 
    if not src .is_dir ():
        _log (f"ERROR: missing {src }")
        return 1 
    try :
        info =prep .normalize_generic (src ,dst ,mode )
        _log (f"[{name }] OK {info }")
        return 0 
    except Exception as exc :
        _log (f"ERROR [{name }]: {exc }")
        return 1 


def main ()->int :
    p =argparse .ArgumentParser (description =__doc__ )
    p .add_argument ("--datasets-root",type =Path ,default =DEFAULT_OUT )
    p .add_argument ("--downloads",type =Path ,default =DEFAULT_DOWNLOADS )
    p .add_argument (
    "--only",
    nargs ="+",
    default =["crack448","pst900","fmb"],
    choices =["crack448","pst900","fmb"],
    )
    p .add_argument ("--copy-mode",choices =["copy","symlink"],default ="copy")
    args =p .parse_args ()
    out =args .datasets_root 
    out .mkdir (parents =True ,exist_ok =True )
    rc =0 
    if "crack448"in args .only :
        rc |=prepare_crack448 (out )
    if "pst900"in args .only :
        rc |=prepare_rgbt ("pst900",out ,args .downloads ,args .copy_mode )
    if "fmb"in args .only :
        rc |=prepare_rgbt ("fmb",out ,args .downloads ,args .copy_mode )
    return rc 


if __name__ =="__main__":
    raise SystemExit (main ())
