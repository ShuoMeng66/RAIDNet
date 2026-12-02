#!/usr/bin/env python3
"""Download and normalize PST900 / FMB (MFNet abandoned).

Default output root: D:/RAIDNet/datasets/
Source downloads: D:/data_crack/RGBT/_downloads/

Unified layout:
  <root>/{train,test}/
    rgb/ | thermal/ | labels/

Idempotent: skips if layout already valid.
Prefer --from-dir pst900=<extracted> / fmb=<extracted> for already-unzipped trees.
"""

from __future__ import annotations 

import argparse 
import json 
import shutil 
import sys 
import urllib .request 
import zipfile 
from pathlib import Path 
from typing import Iterable ,List ,Optional ,Sequence ,Tuple 

_REPO =Path (__file__ ).resolve ().parents [1 ]
ROOT_DEFAULT =_REPO /"data"/"data"
DOWNLOADS_DEFAULT =Path (r"D:\data_crack\RGBT\_downloads")
IMAGE_EXTS ={".png",".jpg",".jpeg",".bmp",".tif",".tiff"}

# PST900: Dropbox often returns HTML; prefer Google Drive via gdown
PST900_URL ="https://www.dropbox.com/s/5eyfi503gp5ri8d/PST900_RGBT_Dataset.zip?dl=1"
PST900_GDRIVE ="https://drive.google.com/uc?id=1hZeM-MvdUC_Btyok7mdF00RV-InbAadm"
PST900_MIN_BYTES =50_000_000 

FMB_MANUAL =(
"https://github.com/JinyuanLiu-CV/SegMiF  (Google Drive / Baidu Yun links)\n"
"  Place extracted tree under downloads/ and re-run --from-dir fmb=<path>"
)


def _log (msg :str )->None :
    print (msg ,flush =True )


def _count_images (folder :Path )->int :
    if not folder .is_dir ():
        return 0 
    return sum (1 for p in folder .rglob ("*")if p .is_file ()and p .suffix .lower ()in IMAGE_EXTS )


def layout_ok (root :Path ,splits :Sequence [str ]=("train","test"))->bool :
    for sp in splits :
        for sub in ("rgb","thermal","labels"):
            if _count_images (root /sp /sub )==0 :
            # also accept Visible/Infrared aliases already resolved by loader — require canonical
                return False 
    return True 


def download (url :str ,dest :Path ,timeout :int =120 ,min_bytes :int =1024 )->bool :
    dest .parent .mkdir (parents =True ,exist_ok =True )
    if dest .is_file ()and dest .stat ().st_size >=min_bytes :
        _log (f"  already downloaded: {dest }")
        return True 
    _log (f"  downloading {url }")
    try :
        req =urllib .request .Request (url ,headers ={"User-Agent":"Mozilla/5.0 dataset-prepare"})
        with urllib .request .urlopen (req ,timeout =timeout )as resp ,dest .open ("wb")as f :
            shutil .copyfileobj (resp ,f )
        size =dest .stat ().st_size 
        _log (f"  saved {dest } ({size } bytes)")
        if size <min_bytes :
            _log (f"  REJECTED: file too small ({size } < {min_bytes }), likely HTML stub")
            dest .unlink (missing_ok =True )
            return False 
        return True 
    except Exception as exc :
        _log (f"  DOWNLOAD FAILED: {exc }")
        if dest .exists ():
            dest .unlink (missing_ok =True )
        return False 


def download_gdrive (url_or_id :str ,dest :Path ,min_bytes :int =1024 )->bool :
    dest .parent .mkdir (parents =True ,exist_ok =True )
    if dest .is_file ()and dest .stat ().st_size >=min_bytes :
        _log (f"  already downloaded: {dest }")
        return True 
    try :
        import gdown 
    except ImportError :
        _log ("  gdown not installed; pip install gdown")
        return False 
    _log (f"  gdown {url_or_id }")
    last_err =None 
    for attempt in range (1 ,4 ):
        try :
            try :
                gdown .download (url_or_id ,str (dest ),quiet =False ,resume =True )
            except TypeError :
                file_id =url_or_id 
                if "id="in url_or_id :
                    file_id =url_or_id .split ("id=")[-1 ].split ("&")[0 ]
                gdown .download (id =file_id ,output =str (dest ),quiet =False )
            if dest .is_file ()and dest .stat ().st_size >=min_bytes :
                return True 
            last_err =f"incomplete file size={dest .stat ().st_size if dest .is_file ()else 0 }"
        except Exception as exc :
            last_err =str (exc )
            _log (f"  gdown attempt {attempt }/3 FAILED: {exc }")
    _log (f"  gdown FAILED after retries: {last_err }")
    return False 


def unzip (zip_path :Path ,out_dir :Path )->Path :
    out_dir .mkdir (parents =True ,exist_ok =True )
    with zipfile .ZipFile (zip_path ,"r")as zf :
        zf .extractall (out_dir )
    return out_dir 


def _find_subdir (parent :Path ,names :Iterable [str ])->Optional [Path ]:
    if not parent .is_dir ():
        return None 
    lower ={p .name .lower ():p for p in parent .iterdir ()if p .is_dir ()}
    for n in names :
        if n .lower ()in lower :
            return lower [n .lower ()]
    return None 


def _link_or_copy (src :Path ,dst :Path ,mode :str )->None :
    dst .parent .mkdir (parents =True ,exist_ok =True )
    if dst .exists ()or dst .is_symlink ():
        return 
    if mode =="symlink":
        try :
            dst .symlink_to (src .resolve ())
            return 
        except OSError :
            pass 
    shutil .copy2 (src ,dst )


def _pair_and_place (
rgb_dir :Path ,
ir_dir :Path ,
lb_dir :Path ,
out_split :Path ,
mode :str ,
)->int :
    rgb ={p .stem :p for p in rgb_dir .rglob ("*")if p .is_file ()and p .suffix .lower ()in IMAGE_EXTS }
    ir ={p .stem :p for p in ir_dir .rglob ("*")if p .is_file ()and p .suffix .lower ()in IMAGE_EXTS }
    lb ={p .stem :p for p in lb_dir .rglob ("*")if p .is_file ()and p .suffix .lower ()in IMAGE_EXTS }
    ids =sorted (set (rgb )&set (ir )&set (lb ))
    for i in ids :
        _link_or_copy (rgb [i ],out_split /"rgb"/f"{i }{rgb [i ].suffix }",mode )
        _link_or_copy (ir [i ],out_split /"thermal"/f"{i }{ir [i ].suffix }",mode )
        _link_or_copy (lb [i ],out_split /"labels"/f"{i }{lb [i ].suffix }",mode )
    return len (ids )


def normalize_generic (src_root :Path ,dst_root :Path ,mode :str ="copy")->dict :
    """Find train/test (or val) with rgb/thermal/labels (flexible names) and normalize."""
    manifest ={"source":str (src_root ),"dest":str (dst_root ),"splits":{}}
    if dst_root .exists ()and layout_ok (dst_root ):
        _log (f"  layout OK, skip normalize: {dst_root }")
        return {"skipped":True ,"dest":str (dst_root )}

    split_map =[]
    seen_out =set ()
    seen_resolved =set ()
    for cand ,out_name in (
    ("train","train"),
    ("Train","train"),
    ("test","test"),
    ("Test","test"),
    ("val","test"),
    ("Val","test"),
    ):
        p =src_root /cand 
        if not p .is_dir ():
            continue 
        key =str (p .resolve ()).lower ()
        if out_name in seen_out or key in seen_resolved :
            continue 
        seen_out .add (out_name )
        seen_resolved .add (key )
        split_map .append ((p ,out_name ))

        # PST900 sometimes: nested .../train
    if not split_map :
        for child in src_root .rglob ("*"):
            if child .is_dir ()and child .name .lower ()in {"train","test"}:
                out_name ="train"if child .name .lower ()=="train"else "test"
                split_map .append ((child ,out_name ))
        seen ={}
        for p ,n in sorted (split_map ,key =lambda x :len (x [0 ].parts )):
            seen .setdefault (n ,p )
        split_map =[(p ,n )for n ,p in seen .items ()]

    if not split_map :
        raise RuntimeError (f"Cannot find train/test under {src_root }")

    if dst_root .exists ():
        shutil .rmtree (dst_root )
    dst_root .mkdir (parents =True )

    for split_dir ,out_name in split_map :
        rgb =(
        _find_subdir (split_dir ,("rgb","visible","vi","image","images"))
        or _find_subdir (split_dir ,("rgb",))
        )
        ir =_find_subdir (split_dir ,("thermal","ir","t","infrared"))
        lb =_find_subdir (split_dir ,("labels","label","gt","mask","segmentationlabel"))
        if rgb is None or ir is None or lb is None :
        # flat: rgb/thermal/labels under parent
            raise RuntimeError (
            f"Missing rgb/thermal/labels under {split_dir }: "
            f"{[c .name for c in split_dir .iterdir ()if c .is_dir ()]}"
            )
        n =_pair_and_place (rgb ,ir ,lb ,dst_root /out_name ,mode )
        manifest ["splits"][out_name ]=n 
        _log (f"  {out_name }: {n } pairs")

    (dst_root /"split_manifest.json").write_text (json .dumps (manifest ,indent =2 ),encoding ="utf-8")
    return manifest 


def prepare_pst900 (
root :Path ,
downloads :Path ,
from_zip :Optional [Path ],
mode :str ,
from_dir :Optional [Path ]=None ,
)->dict :
    dst =root /"pst900"
    if layout_ok (dst ):
        _log (f"[PST900] already ready: {dst }")
        return {"status":"ok","path":str (dst )}

        # Prefer already-extracted tree
    src_dir =from_dir 
    if src_dir is None :
        cand =downloads /"PST900"
        if cand .is_dir ()and (cand /"train").is_dir ():
            src_dir =cand 
    if src_dir is not None and Path (src_dir ).is_dir ():
        return {"status":"ok","path":str (dst ),"manifest":normalize_generic (Path (src_dir ),dst ,mode )}

    zip_path =from_zip 
    if zip_path is None :
        zip_path =downloads /"PST900_RGBT_Dataset.zip"
        ok =False 
        if zip_path .is_file ()and zip_path .stat ().st_size <PST900_MIN_BYTES :
            zip_path .unlink (missing_ok =True )
        if zip_path .is_file ()and zip_path .stat ().st_size >=PST900_MIN_BYTES :
            ok =True 
        if not ok :
            ok =download_gdrive (PST900_GDRIVE ,zip_path ,min_bytes =PST900_MIN_BYTES )
        if not ok :
            ok =download (PST900_URL ,zip_path ,min_bytes =PST900_MIN_BYTES )
        if not ok :
            return {
            "status":"manual",
            "hint":(
            f"Download PST900 zip to {zip_path } or place extracted tree at {downloads /'PST900'}\n"
            f"  Google Drive: https://drive.google.com/open?id=1hZeM-MvdUC_Btyok7mdF00RV-InbAadm\n"
            f"  Then: --from-zip pst900={zip_path }  or  --from-dir pst900={downloads /'PST900'}"
            ),
            }

    extract =downloads /"PST900_extract"
    if extract .exists ():
        shutil .rmtree (extract )
    try :
        unzip (zip_path ,extract )
    except zipfile .BadZipFile :
        zip_path .unlink (missing_ok =True )
        return {
        "status":"manual",
        "hint":f"Bad zip at {zip_path }; re-download from Google Drive id=1hZeM-MvdUC_Btyok7mdF00RV-InbAadm",
        }
    src =extract 
    candidates =[p for p in extract .rglob ("train")if p .is_dir ()]
    if candidates :
        src =candidates [0 ].parent 
    return {"status":"ok","path":str (dst ),"manifest":normalize_generic (src ,dst ,mode )}


def prepare_fmb (
root :Path ,
downloads :Path ,
from_zip :Optional [Path ],
mode :str ,
from_dir :Optional [Path ]=None ,
)->dict :
    dst =root /"fmb"
    if layout_ok (dst ):
        _log (f"[FMB] already ready: {dst }")
        return {"status":"ok","path":str (dst )}

    src_dir =from_dir 
    if src_dir is None :
        cand =downloads /"FMB"
        if cand .is_dir ()and (cand /"train").is_dir ():
            src_dir =cand 
    if src_dir is not None and Path (src_dir ).is_dir ():
        try :
            return {"status":"ok","path":str (dst ),"manifest":normalize_generic (Path (src_dir ),dst ,mode )}
        except Exception as exc :
            return {"status":"error","error":str (exc ),"hint":FMB_MANUAL }

    if from_zip is None :
        cands =list (downloads .glob ("*FMB*"))+list (downloads .glob ("*fmb*"))+list (downloads .glob ("*SegMiF*"))
        # Prefer directories over zips named FMB
        dirs =[c for c in cands if c .is_dir ()]
        zips =[c for c in cands if c .is_file ()]
        from_zip =(dirs [0 ]if dirs else None )or (zips [0 ]if zips else None )

    if from_zip is None or not Path (from_zip ).exists ():
        return {
        "status":"manual",
        "hint":f"[FMB] Auto-download unavailable (Drive/Baidu).\n{FMB_MANUAL }",
        }

    src_path =Path (from_zip )
    extract =downloads /"FMB_extract"
    if src_path .is_file ()and src_path .suffix .lower ()==".zip":
        if extract .exists ():
            shutil .rmtree (extract )
        unzip (src_path ,extract )
        src =extract 
    else :
        src =src_path 

    try :
        return {"status":"ok","path":str (dst ),"manifest":normalize_generic (src ,dst ,mode )}
    except Exception as exc :
        return {"status":"error","error":str (exc ),"hint":FMB_MANUAL }


def parse_from_zip (items :List [str ])->dict :
    out ={}
    for item in items :
        if "="not in item :
            continue 
        k ,v =item .split ("=",1 )
        out [k .strip ().lower ()]=Path (v .strip ())
    return out 


def main ()->int :
    p =argparse .ArgumentParser (description =__doc__ )
    p .add_argument ("--root",type =Path ,default =ROOT_DEFAULT )
    p .add_argument ("--downloads",type =Path ,default =DOWNLOADS_DEFAULT )
    p .add_argument ("--datasets",nargs ="+",default =["pst900","fmb"],choices =["pst900","fmb"])
    p .add_argument ("--from-zip",nargs ="*",default =[],help ="pst900=PATH fmb=PATH")
    p .add_argument ("--from-dir",nargs ="*",default =[],help ="pst900=PATH fmb=PATH (extracted)")
    p .add_argument ("--copy-mode",choices =["copy","symlink"],default ="copy")
    args =p .parse_args ()

    root =args .root 
    downloads =args .downloads 
    downloads .mkdir (parents =True ,exist_ok =True )
    root .mkdir (parents =True ,exist_ok =True )
    zips =parse_from_zip (args .from_zip )
    dirs =parse_from_zip (args .from_dir )

    report ={}
    if "pst900"in args .datasets :
        _log ("=== PST900 ===")
        report ["pst900"]=prepare_pst900 (
        root ,downloads ,zips .get ("pst900"),args .copy_mode ,from_dir =dirs .get ("pst900")
        )
    if "fmb"in args .datasets :
        _log ("=== FMB ===")
        report ["fmb"]=prepare_fmb (
        root ,downloads ,zips .get ("fmb"),args .copy_mode ,from_dir =dirs .get ("fmb")
        )

    out =root /"prepare_report.json"
    out .write_text (json .dumps (report ,indent =2 ),encoding ="utf-8")
    _log (f"Report: {out }")
    for name ,info in report .items ():
        st =info .get ("status")
        if st =="manual":
            _log (info .get ("hint",""))
        elif st =="error":
            _log (f"[{name }] ERROR: {info .get ('error')}")
        else :
            _log (f"[{name }] OK -> {info .get ('path')}")
    if all (v .get ("status")in {"manual","error"}for v in report .values ()):
        return 2 
    return 0 


if __name__ =="__main__":
    raise SystemExit (main ())
