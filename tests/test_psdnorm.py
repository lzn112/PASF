from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from tentsleep.models import PSDNorm, build_model


class PSDNormLayerTests(unittest.TestCase):
    def test_filter_one_whitening_matches_instance_norm(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(8, 4, 97)
        actual = PSDNorm(
            filter_size=1,
            n_channels=4,
            whitening=True,
            reg=1e-5,
        )(x)
        expected = nn.InstanceNorm1d(4, affine=False, eps=1e-5)(x)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_running_barycenter_survives_state_dict_round_trip(self) -> None:
        torch.manual_seed(11)
        layer = PSDNorm(filter_size=5, n_channels=3)
        layer.train()
        train_x = torch.randn(4, 3, 101)
        layer(train_x)
        self.assertTrue(bool(layer.barycenter_initialized.item()))

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "psdnorm.pt"
            torch.save(layer.state_dict(), state_path)
            restored = PSDNorm(filter_size=5, n_channels=3)
            restored.load_state_dict(torch.load(state_path, weights_only=True))
            restored.eval()
            layer.eval()
            test_x = torch.randn(2, 3, 101)
            torch.testing.assert_close(restored(test_x), layer(test_x))

    def test_eval_before_training_has_clear_error(self) -> None:
        layer = PSDNorm(filter_size=5, n_channels=2).eval()
        with self.assertRaisesRegex(RuntimeError, "uninitialized"):
            layer(torch.randn(2, 2, 33))

    def test_promoted_log_target_preserves_checkpoint_output(self) -> None:
        torch.manual_seed(17)
        layer = PSDNorm(filter_size=5, n_channels=3)
        layer.train()
        layer(torch.randn(4, 3, 65))
        layer.eval()
        x = torch.randn(2, 3, 65)
        expected = layer(x)
        source_barycenter = layer.barycenter.detach().clone()

        target = layer.promote_barycenter_to_target()
        actual = layer(x)

        self.assertIsInstance(target, nn.Parameter)
        self.assertEqual(target.numel(), 9)
        self.assertTrue(target.requires_grad)
        torch.testing.assert_close(layer.barycenter, source_barycenter)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


class PSDNormUSleepTests(unittest.TestCase):
    def test_model_factory_replaces_first_three_encoder_norms(self) -> None:
        cfg = SimpleNamespace(
            name="usleep_official",
            num_classes=5,
            depth=4,
            kernel_size=9,
            init_filters=5,
            complexity_factor=2.0,
            transition_window=1,
            activation="elu",
            dense_classifier_activation="tanh",
            norm="psdnorm",
            psdnorm_filter_size=5,
            psdnorm_num_layers=3,
        )
        model = build_model(cfg, in_channels=1, input_samples=64, n_periods=2)
        psd_layers = [module for module in model.modules() if isinstance(module, PSDNorm)]
        self.assertEqual(len(psd_layers), 3)
        self.assertEqual([layer.filter_size for layer in psd_layers], [5, 5, 5])
        self.assertEqual(sum(isinstance(module, nn.BatchNorm1d) for module in model.modules()), 10)

        model.train()
        x = torch.randn(2, 2, 1, 64)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 2, 5))
        logits.square().mean().backward()
        self.assertTrue(all(bool(layer.barycenter_initialized.item()) for layer in psd_layers))
        self.assertTrue(torch.isfinite(logits).all())

    def test_batchnorm_model_state_keys_remain_backward_compatible(self) -> None:
        cfg = SimpleNamespace(
            name="usleep_official",
            num_classes=5,
            depth=2,
            kernel_size=9,
            init_filters=5,
            complexity_factor=2.0,
            transition_window=1,
            activation="elu",
            dense_classifier_activation="tanh",
            norm="batchnorm",
        )
        model = build_model(cfg, in_channels=1, input_samples=64, n_periods=2)
        self.assertIn("encoders.0.conv.bn.weight", model.state_dict())
        self.assertNotIn("encoders.0.conv.norm.weight", model.state_dict())


class PSDNormSleepBandTests(unittest.TestCase):
    def test_factory_replaces_first_three_bn_layers_after_activation(self) -> None:
        cfg = SimpleNamespace(
            name="sleepband_official_1eeg",
            num_classes=5,
            norm="psdnorm",
            dropout=0.0,
            d_model=16,
            frontend_num_filters=4,
            frontend_kernel_size=5,
            sleepband_transformer_layers=1,
            sleepband_transformer_heads=4,
            psdnorm_filter_size=5,
            psdnorm_num_layers=3,
            psdnorm_momentum=0.01,
            psdnorm_reg=1e-5,
            psdnorm_bias_learnable=False,
            psdnorm_target_learnable=False,
            psdnorm_detrend=False,
            psdnorm_whitening=False,
            use_mean_teacher=False,
        )
        model = build_model(cfg, in_channels=1, input_samples=256, n_periods=3)
        psd_layers = [module for module in model.modules() if isinstance(module, PSDNorm)]
        batch_norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm1d)]
        self.assertEqual(len(psd_layers), 3)
        self.assertEqual(len(batch_norms), 1)
        model.train()
        logits = model(torch.randn(2, 3, 1, 256))
        self.assertEqual(tuple(logits.shape), (2, 3, 5))
        self.assertTrue(all(bool(module.barycenter_initialized.item()) for module in psd_layers))


if __name__ == "__main__":
    unittest.main()
