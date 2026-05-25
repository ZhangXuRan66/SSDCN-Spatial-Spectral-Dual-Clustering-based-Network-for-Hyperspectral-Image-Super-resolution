# SSDCN：Spatial-Spectral Dual-Clustering-based Network for Hyperspectral Image Super resolution
## Model Files

`tensor_decomposition2` is the model file for ×4 hyperspectral image single-image super-resolution.

`tensor_decompositionX2` is the model file for ×2 hyperspectral image single-image super-resolution.

`tensor_decompositionX8` is the model file for ×8 hyperspectral image single-image super-resolution.

The model can be called as follows:

```python
from models.tensor_decomposition2 import main

model = main(in_channels=102)
```

The model has three outputs. Taking the ×4 model as an example:

```python
final_out, LR_re2, LR_re
```

where:

* `final_out`: the super-resolved HSI;
* `LR_re2`: the reconstruction result at the ×2 scale level;
* `LR_re`: the reconstruction result at the ×1 scale level.

## Loss Function

The loss function is defined as follows:

```python
loss = criterion(outputs, to_variable(reference))

loss1 = criterion(out1, to_variable(downX2(reference)))
loss2 = criterion(out2, to_variable(downX2(downX2(reference))))

if config["is_SAMLoss"]:
    SAM_loss = config["weight_of_SAMLoss"] * SAM(outputs, to_variable(reference))

if config["is_gradLoss"]:
    grad_loss = config["weight_of_gradLoss"] * LossFunction.compute_grad_loss(
        outputs, to_variable(reference), 102, 64, 64
    )

loss = loss + 0.5 * loss1 + loss2 + loss3 + grad_loss + SAM_loss
```

## Note

The experiments in this paper are conducted under a simulated setting based on Gaussian downsampling.

If your experiments are based on interpolation downsampling, please remove the reconstruction loss at the ×1 scale level from the loss function, while keeping the other settings unchanged.

