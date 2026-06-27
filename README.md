# Rectified Flow DiT on CIFAR-100

## Usage

```bash
python train.py      # training
python test.py       # generate 100 class-conditioned images
```

## Training

```python
t   = Uniform(0, 1)                         # random timestep
x_t = (1 - t) * x_0 + t * x_1               # linear interpolation between real image and noise
v   = x_1 - x_0                              # target velocity field
L   = MSE(model(x_t, t, label), v)           # predict the straight-line direction
```

训练时 t 随机采样，覆盖整个 [0,1] 空间，保证模型搜索充分。

## Sampling

训练中评估用均匀步长（充分检验），最终生成用非均匀步长加速：

```
t = s^2,  s ∈ linspace(0, 1, num_steps)      // test.py: 前期大步跳, 后期小步精修
x = x + model(x, t, label) * dt              // Euler 解 dx/dt = v(x,t)
```
