"""Connectivity priors for SensorReliabilityArbiter (SRA)."""
import torch 
import torch .nn as nn 
import torch .nn .functional as F 


class ConnectivityPrior (nn .Module ):
    """轻量级TopFusion风格的空间拓扑证据，用于裂缝连通性

    Args:
        kernel_size: 卷积核大小，默认5
        eps: 数值稳定性常数，默认1e-6
    """

    def __init__ (self ,kernel_size =5 ,eps =1e-6 ):
        super ().__init__ ()
        kernel_size =max (3 ,int (kernel_size ))
        if kernel_size %2 ==0 :
            kernel_size +=1 
        self .kernel_size =kernel_size 
        self .eps =float (eps )
        center =kernel_size //2 

        # 创建方向线检测核
        kernels =torch .zeros (4 ,1 ,kernel_size ,kernel_size )
        kernels [0 ,0 ,center ,:]=1.0 # 水平
        kernels [1 ,0 ,:,center ]=1.0 # 垂直
        for i in range (kernel_size ):
            kernels [2 ,0 ,i ,i ]=1.0 # 对角线1
            kernels [3 ,0 ,i ,kernel_size -1 -i ]=1.0 # 对角线2
        kernels =kernels /kernels .sum (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )

        # 邻域核
        neighbor =torch .ones (1 ,1 ,3 ,3 )
        neighbor [0 ,0 ,1 ,1 ]=0.0 

        self .register_buffer ("line_kernels",kernels )
        self .register_buffer ("neighbor_kernel",neighbor )

    @staticmethod 
    def boundary_residual (x ):
        """计算边界残差"""
        return x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )

    def normalize (self ,x ):
        """归一化到[0, 1]"""
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )
        return (x /scale ).clamp (0.0 ,3.0 )/3.0 

    def edge_map (self ,x ):
        """提取边缘图"""
        return self .normalize (self .boundary_residual (x ).abs ().mean (dim =1 ,keepdim =True ))

    def directional_lines (self ,edge ):
        """检测方向线"""
        return F .conv2d (edge ,self .line_kernels .to (dtype =edge .dtype ),padding =self .kernel_size //2 )

    @staticmethod 
    def soft_close (x ):
        """软闭运算"""
        dilated =F .max_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )
        return -F .max_pool2d (-dilated ,kernel_size =3 ,stride =1 ,padding =1 )

    def forward (self ,detail_feat ,stable_feat ):
        """前向传播

        Args:
            detail_feat: 细节特征（RGB）
            stable_feat: 稳定特征（IR）

        Returns:
            包含拓扑证据的字典：
            - line: 线证据
            - endpoint: 端点
            - gap: 间隙
            - agreement: 一致性
            - conflict: 冲突
            - direction_prior: 方向先验
        """
        detail_edge =self .edge_map (detail_feat )
        stable_edge =self .edge_map (stable_feat )
        detail_lines =self .directional_lines (detail_edge )
        stable_lines =self .directional_lines (stable_edge )
        line_stack =0.5 *(detail_lines +stable_lines )
        line_evidence =line_stack .amax (dim =1 ,keepdim =True ).clamp (0.0 ,1.0 )

        base =torch .maximum (detail_edge ,stable_edge )
        degree =F .conv2d (base ,self .neighbor_kernel .to (dtype =base .dtype ),padding =1 )
        endpoint =(base *torch .sigmoid (2.0 *(1.75 -degree ))).clamp (0.0 ,1.0 )
        junction =(base *torch .sigmoid (2.0 *(degree -2.75 ))).clamp (0.0 ,1.0 )
        easy_gap =(self .soft_close (line_evidence )-line_evidence ).clamp (0.0 ,1.0 )
        agreement =torch .sqrt ((detail_lines .amax (dim =1 ,keepdim =True )*stable_lines .amax (dim =1 ,keepdim =True )).clamp_min (0.0 ))
        agreement =agreement .clamp (0.0 ,1.0 )
        conflict =(detail_edge -stable_edge ).abs ().clamp (0.0 ,1.0 )
        direction_prior =self .normalize (line_stack )

        return {
        "line":line_evidence ,
        "endpoint":endpoint ,
        "gap":torch .maximum (junction ,easy_gap ),
        "agreement":agreement ,
        "conflict":conflict ,
        "direction_prior":direction_prior ,
        }


class ConnectivityDirectionPrior (nn .Module ):
    """单流方向先验，用于 Topo-SWC 的裂缝线证据

    Args:
        kernel_size: 卷积核大小，默认5
        eps: 数值稳定性常数，默认1e-6
    """

    def __init__ (self ,kernel_size =5 ,eps =1e-6 ):
        super ().__init__ ()
        self .evidence =ConnectivityPrior (kernel_size =kernel_size ,eps =eps )

    def forward (self ,x ):
        edge =self .evidence .edge_map (x )
        lines =self .evidence .directional_lines (edge )
        return self .evidence .normalize (lines )
