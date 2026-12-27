import unittest
import torch
from experiment import DigitCNN, covariance, coral_loss


class SmokeTests(unittest.TestCase):
    def test_covariance(self):
        x = torch.tensor([[1., 2.], [3., 4.]])
        self.assertTrue(torch.allclose(covariance(x), torch.full((2, 2), 2.)))

    def test_coral_identity_and_gradient(self):
        x = torch.randn(8, 4, requires_grad=True)
        self.assertAlmostEqual(coral_loss(x, x).item(), 0.)
        loss = coral_loss(x, x.detach() * 2)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_model_shapes(self):
        logits, features = DigitCNN()(torch.randn(2, 1, 28, 28))
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(features.shape, (2, 128))


if __name__ == "__main__":
    unittest.main()
