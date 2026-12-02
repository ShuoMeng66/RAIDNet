"""Shim — use ``model.backbone.dis.builder``."""

from model .backbone .dis .builder import (
DIS_CALIBRATED ,
build_model ,
make_dis ,
make_dis_calibrated ,
)

__all__ =[
"build_model",
"make_dis",
"make_dis_calibrated",
"DIS_CALIBRATED",
]
