"""RAID-Net model package.

The active backbone is the dual-stream model exposed through
the existing DIS/DLSC/SRA/HDR names.
"""

from model .backbone .dis .builder import build_model 
from model .model import RAIDNet ,build_raidnet 

__all__ =["RAIDNet","build_raidnet","build_model"]
