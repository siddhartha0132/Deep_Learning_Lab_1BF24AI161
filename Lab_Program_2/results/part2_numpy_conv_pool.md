# Part 2 - NumPy convolution & max-pooling (script output)

## a) Worked example

Input X (5x5):
```
[[1 2 0 1 3]
 [0 1 3 2 1]
 [2 1 0 1 0]
 [1 0 2 3 1]
 [3 1 1 0 2]]
```
Kernel K (3x3, vertical-edge detector):
```
[[ 1  0 -1]
 [ 1  0 -1]
 [ 1  0 -1]]
```
Y[0,0] = sum(X[0:3,0:3] * K) = 0
Output size = (5 - 3 + 2*0)/1 + 1 = 3  ->  Y (stride 1, no padding):
```
[[ 0  0 -1]
 [-2 -4  3]
 [ 3 -2  0]]
```
Stride 2, padding 1: size = (5 - 3 + 2)/2 + 1 = 3  ->
```
[[-3  0  3]
 [-2 -4  6]
 [-1 -2  3]]
```
Max-pool 2x2 / stride 2 on
```
[[1 3 2 4]
 [5 6 1 2]
 [7 2 9 0]
 [1 8 3 4]]
```
-> 
```
[[6 4]
 [8 9]]
```

## b) Correctness vs PyTorch

| Op | k | stride | padding | Output shape | max |im2col - torch| | max |naive - torch| |
|---|---|---|---|---|---|---|
| conv2d | 1 | 1 | 0 | (4, 8, 32, 32) | 1.8e-15 | 1.3e-15 |
| conv2d | 3 | 1 | 0 | (4, 8, 30, 30) | 8.9e-15 | 1.1e-14 |
| conv2d | 3 | 1 | 1 | (4, 8, 32, 32) | 7.1e-15 | 1.1e-14 |
| conv2d | 3 | 2 | 1 | (4, 8, 16, 16) | 7.1e-15 | 7.1e-15 |
| conv2d | 5 | 1 | 2 | (4, 8, 32, 32) | 1.6e-14 | 2.1e-14 |
| conv2d | 5 | 2 | 0 | (4, 8, 14, 14) | 1.4e-14 | 1.4e-14 |
| conv2d | 7 | 3 | 3 | (4, 8, 11, 11) | 1.8e-14 | 3.6e-14 |
| maxpool2d | 2 | 2 | 0 | (4, 3, 16, 16) | 0.0e+00 | 0.0e+00 |
| maxpool2d | 3 | 2 | 0 | (4, 3, 15, 15) | 0.0e+00 | 0.0e+00 |
| maxpool2d | 3 | 1 | 1 | (4, 3, 32, 32) | 0.0e+00 | 0.0e+00 |
| maxpool2d | 3 | 2 | 1 | (4, 3, 16, 16) | 0.0e+00 | 0.0e+00 |
| maxpool2d | 4 | 4 | 0 | (4, 3, 8, 8) | 0.0e+00 | 0.0e+00 |

## c) Speed comparison (x: 8x3x32x32, w: 16x3x3x3, padding 1)

| Implementation | Time (ms) | Speed-up vs naive |
|---|---|---|
| NumPy naive loops | 207.42 | 1x |
| NumPy im2col + GEMM | 0.32 | 643x |
| PyTorch F.conv2d | 0.04 | 4906x |

## d) Hand-crafted kernels -> results/part2_kernels.png

## e) NumPy forward pass shapes
input (1, 3, 32, 32) -> conv (1, 4, 32, 32) -> ReLU (1, 4, 32, 32) -> maxpool (1, 4, 16, 16)
