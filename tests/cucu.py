import torch
from cuequivariance_torch import triangle_multiplicative_update
if torch.cuda.is_available():
    device = torch.device("cuda")
    batch_size, seq_len, hidden_dim = 1, 128, 128
    # Create input tensor
    x = torch.randn(batch_size, seq_len, seq_len, hidden_dim, requires_grad=True, device=device)
    # Create mask (1 for valid positions, 0 for masked)
    mask = torch.ones(batch_size, seq_len, seq_len, device=device)
    # Perform triangular multiplication
    output = triangle_multiplicative_update(
        x=x,
        direction="outgoing",  # or "incoming"
        mask=mask,
    )
    print(output.shape)  # torch.Size([1, 128, 128, 128])
    # Create gradient tensor and perform backward pass
    grad_out = torch.randn_like(output)
    output.backward(grad_out)
    # Access gradients
    print(x.grad.shape)  # torch.Size([1, 128, 128, 128]