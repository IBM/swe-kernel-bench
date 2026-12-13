"""ReLU-squared activation (y = relu(x)^2) forward + backward.

BEFORE: eager PyTorch composition torch.square(torch.nn.functional.relu(x))
with autograd (separate relu and square kernel launches plus a saved
intermediate).

AFTER: a fused Triton kernel pair -- one program per row computing
y = max(x, 0)^2 in a single pass, and dX = dY * 2 * relu(X) reading only the
saved input.
"""
