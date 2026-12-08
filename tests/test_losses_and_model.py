import unittest

try:
    import torch
    from curvas.losses import MultiRaterCurvasLoss
    from curvas.model import CurvasResUNet3D
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed in current interpreter")
class TestModelAndLoss(unittest.TestCase):
    def test_resunet3d_forward_and_loss_backward(self):
        model = CurvasResUNet3D(in_channels=1, base_channels=8, use_grad_checkpoint=False)
        criterion = MultiRaterCurvasLoss()
        x = torch.randn(1, 1, 32, 32, 32)
        target = torch.rand(1, 1, 32, 32, 32)
        weights = torch.ones(1, 1, 32, 32, 32)

        main_logits, ds_logits = model(x)
        self.assertEqual(main_logits.shape, (1, 1, 32, 32, 32))
        self.assertEqual(len(ds_logits), 2)

        loss = criterion(main_logits, ds_logits, target, weights)
        loss.backward()
        self.assertGreater(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
