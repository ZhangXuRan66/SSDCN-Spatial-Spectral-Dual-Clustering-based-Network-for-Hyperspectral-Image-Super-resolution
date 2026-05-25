# SSDCN：Spatial-Spectral Dual-Clustering-based Network for Hyperspectral Image Super resolution
tensor_decomposition2 是用于高光谱图像四倍单图超分辨率的模型文件
tensor_decompositionX2 是用于高光谱图像二倍单图超分辨率的模型文件
tensor_decompositionX8 是用于高光谱图像八倍单图超分辨率的模型文件
你可以通过： 
from models.tensor_decomposition2 import main
model=main(in_channels=102)
来调用该模型,该模型最终会有三个输出(以4倍为例)：final_out, LR_re2, LR_re
final_out：超分HSI，LR_re2:×2尺度层级重建结果，LR_re:×1尺度层级重建结果
损失函数为：
loss = criterion(outputs, to_variable(reference))  
loss1 = criterion(out1, to_variable(downX2(reference)))
loss2 = criterion(out2, to_variable(downX2(downX2(reference))))
if config["is_SAMLoss"]:
      SAM_loss = config["weight_of_SAMLoss"]*SAM(outputs, to_variable(reference))
if config["is_gradLoss"]:
      grad_loss=config["weight_of_gradLoss"]*LossFunction.compute_grad_loss(outputs,to_variable(reference),102,64,64)
loss = loss+0.5*loss1+loss2+loss3+grad_loss+SAM_loss
本文的实验是基于高斯下采样的仿真实验，如果您的实验是基于插值下采样的仿真实验请在损失函数中去掉一倍尺度层级重建损失，其他保持不变。
