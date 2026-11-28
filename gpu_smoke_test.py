
import torch
import torch.nn as nn
from monai.networks.nets import UNet

# ==========================================
# 1. GPU VERIFICATION
# ==========================================

print("=" * 55)
print("GPU VERIFICATION")
print("=" * 55)

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available.")
    raise SystemExit

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

total_vram = (
    torch.cuda.get_device_properties(0).total_memory / 1024**3
)

print(f"Total VRAM: {total_vram:.2f} GB")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# ==========================================
# 2. CREATE ORIGINAL MONAI 3D U-NET
# ==========================================

print("\nCreating original MONAI 3D U-Net...")

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(device)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model created successfully.")
print("Trainable parameters:", f"{parameters:,}")

# ==========================================
# 3. CREATE SYNTHETIC MRI PATCH
# ==========================================

PATCH_SIZE = 96
BATCH_SIZE = 1

print("\nCreating synthetic MRI patch...")

input_tensor = torch.randn(
    BATCH_SIZE,
    4,
    PATCH_SIZE,
    PATCH_SIZE,
    PATCH_SIZE,
    device=device
)

target = torch.randint(
    0,
    4,
    (
        BATCH_SIZE,
        PATCH_SIZE,
        PATCH_SIZE,
        PATCH_SIZE
    ),
    device=device
)

print("Input shape:", tuple(input_tensor.shape))
print("Target shape:", tuple(target.shape))

# ==========================================
# 4. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

# ==========================================
# 5. FORWARD AND BACKWARD PASS
# ==========================================

print("\nStarting forward and backward pass...")

try:

    model.train()

    optimizer.zero_grad(set_to_none=True)

    # Mixed precision
    with torch.amp.autocast(
        "cuda",
        dtype=torch.float16
    ):

        output = model(input_tensor)

        loss = criterion(
            output,
            target
        )

    print("Output shape:", tuple(output.shape))
    print("Loss:", loss.item())

    loss.backward()

    optimizer.step()

    print("\nSUCCESS: Forward and backward passes completed.")

except torch.cuda.OutOfMemoryError:

    print("\nCUDA OUT OF MEMORY!")
    print("96³ patch exceeds available GPU memory.")

except Exception as e:

    print("\nERROR:", str(e))

finally:

    torch.cuda.synchronize()

    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

    current_allocated = (
        torch.cuda.memory_allocated() / 1024**3
    )

    print("\n" + "=" * 55)
    print("MEMORY REPORT")
    print("=" * 55)

    print(f"Total VRAM: {total_vram:.2f} GB")

    print(
        f"Peak allocated VRAM: {peak_allocated:.2f} GB"
    )

    print(
        f"Peak reserved VRAM:  {peak_reserved:.2f} GB"
    )

    print(
        f"Current allocated VRAM: {current_allocated:.2f} GB"
    )

    print("=" * 55)

   
    del model, input_tensor, target, optimizer, criterion

    if 'output' in locals():
        del output

    if 'loss' in locals():
        del loss

    torch.cuda.empty_cache()

    print("\nGPU memory cache cleared.")

    torch.cuda.empty_cache()

    print("\nGPU memory cache cleared.")
