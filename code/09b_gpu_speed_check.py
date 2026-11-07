"""
09b_gpu_speed_check.py -- why 09 trains in plain fp32 on this GPU.

GTX 1650 Ti (Turing TU117) has no tensor cores. One ResNet-18 training step
(batch 256, 32x32, 43 classes) under four settings, after 5 warmup steps.
Usage: python code/09b_gpu_speed_check.py  -> results/09b_gpu_speed_check.txt
"""
import time, torch, torch.nn as nn, torch.nn.functional as F, torchvision
torch.backends.cudnn.benchmark = True
dev = "cuda"
def model():
    m = torchvision.models.resnet18(num_classes=43)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); m.maxpool = nn.Identity()
    return m.to(dev)
x = torch.randn(256, 3, 32, 32, device=dev); y = torch.randint(0, 43, (256,), device=dev)
for name, amp, cl in [("fp32 NCHW", False, False), ("fp16 NCHW", True, False), ("fp16 NHWC", True, True), ("fp32 NHWC", False, True)]:
    m = model()
    if cl: m = m.to(memory_format=torch.channels_last)
    xx = x.contiguous(memory_format=torch.channels_last) if cl else x
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    sc = torch.amp.GradScaler(enabled=amp)
    def step():
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(m(xx), y)
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    for _ in range(5): step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10): step()
    torch.cuda.synchronize(); dt = (time.time() - t) / 10
    print(f"{name}: {dt*1000:.0f} ms/step -> {256/dt:.0f} img/s", flush=True)
