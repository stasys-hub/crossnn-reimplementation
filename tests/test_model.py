import torch
import torch.nn.functional as F

from scripts.train_crossnn import masked_forward_grad


def test_masked_forward_grad_shape():
    torch.manual_seed(0)
    x = torch.randint(-1, 2, (16, 2000), dtype=torch.int8)
    w = torch.randn(5, 2000)
    y = torch.randint(0, 5, (16,))
    logits, grad = masked_forward_grad(x, w, y, mask_rate=0.9975)
    assert logits.shape == (16, 5)
    assert grad.shape == (5, 2000)


def test_masked_gradient_is_sparse():
    torch.manual_seed(0)
    x = torch.randint(-1, 2, (16, 2000), dtype=torch.int8)
    w = torch.randn(5, 2000)
    y = torch.randint(0, 5, (16,))
    _, grad = masked_forward_grad(x, w, y, mask_rate=0.99)
    touched = (grad != 0).any(dim=0).sum().item()
    assert 0 < touched < 2000


def test_masked_gradient_exact_when_nothing_is_masked():
    """mask_rate=0 -> all features kept -> manual grad == autograd grad."""
    torch.manual_seed(0)
    x = torch.randint(-1, 2, (3, 200), dtype=torch.int8)
    y = torch.randint(0, 5, (3,))
    w = torch.randn(5, 200, requires_grad=True)
    logits, grad = masked_forward_grad(x, w, y, mask_rate=0.0)
    loss = F.cross_entropy(logits, y, reduction="sum")
    grad_d = torch.autograd.grad(loss, w)[0]
    assert torch.allclose(grad, grad_d, atol=1e-6)
