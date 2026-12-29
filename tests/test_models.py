"""Step 5 tests: Base U-Net building blocks, shapes, features and gradients."""
from __future__ import annotations

import pytest
import torch

from birdseg.config import Config
from birdseg.models.attention_unet import (
    AttentionGate,
    AttentionUNet,
    AttentionUNetWithClassifier,
    AttentionUpBlock,
)
from birdseg.models.build import UNetWithClassifier, build_model
from birdseg.models.heads import ClassifierHead
from birdseg.models.unet import DoubleConv, DownBlock, UNet, UpBlock

SMALL_FEATURES = (8, 16, 32, 64)


def test_doubleconv_downblock_upblock_shapes_and_mask_alignment():
    x = torch.randn(2, 3, 32, 32)
    dc = DoubleConv(3, 8)
    assert dc(x).shape == (2, 8, 32, 32)

    down = DownBlock(8, 16)
    assert down(torch.randn(2, 8, 32, 32)).shape == (2, 16, 16, 16)

    low = torch.randn(2, 32, 8, 8)
    skip = torch.randn(2, 16, 16, 16)
    up_bilinear = UpBlock(in_channels=32, skip_channels=16, out_channels=8, bilinear=True)
    assert up_bilinear(low, skip).shape == (2, 8, 16, 16)
    up_transposed = UpBlock(in_channels=32, skip_channels=16, out_channels=8, bilinear=False)
    assert up_transposed(low, skip).shape == (2, 8, 16, 16)


def test_upblock_handles_odd_spatial_sizes():
    low = torch.randn(1, 32, 8, 8)
    skip = torch.randn(1, 16, 15, 17)
    up = UpBlock(in_channels=32, skip_channels=16, out_channels=8, bilinear=True)
    assert up(low, skip).shape == (1, 8, 15, 17)


def test_unet_output_shapes_and_raw_logits_contract():
    torch.manual_seed(0)
    model = UNet(in_channels=3, out_channels=1, features=SMALL_FEATURES).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
        logits_from_features, feats = model.forward_with_features(x)
        pooled = model.get_encoder_features(x)

    assert logits.shape == (2, 1, 64, 64)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits, logits_from_features)
    assert feats.shape == (2, SMALL_FEATURES[-1] * 2)
    assert pooled.shape == (2, SMALL_FEATURES[-1] * 2)
    assert torch.allclose(feats, pooled)
    # Output is raw logits from a 1x1 conv — no sigmoid inside the model.
    assert isinstance(model.out_conv, torch.nn.Conv2d)
    assert not any(isinstance(m, torch.nn.Sigmoid) for m in model.modules())

    # Multiple output channels are supported (still raw logits).
    model2 = UNet(in_channels=3, out_channels=2, features=SMALL_FEATURES).eval()
    with torch.no_grad():
        assert model2(x).shape == (2, 2, 64, 64)


def test_unet_handles_non_divisible_input_size():
    model = UNet(in_channels=3, out_channels=1, features=SMALL_FEATURES).eval()
    x = torch.randn(1, 3, 50, 70)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 50, 70)


def test_unet_default_features_shapes_and_parameter_count():
    model = UNet()  # default 64,128,256,512
    assert model.features == [64, 128, 256, 512]
    total = sum(p.numel() for p in model.parameters())
    assert 25_000_000 < total < 35_000_000
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
        feats = model.get_encoder_features(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)
    assert feats.shape == (1, 1024)


def test_unet_gradients_flow():
    torch.manual_seed(1)
    model = UNet(in_channels=3, out_channels=1, features=SMALL_FEATURES).train()
    x = torch.randn(2, 3, 64, 64)
    logits, feats = model.forward_with_features(x)
    loss = logits.mean() + feats.square().mean()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert model.enc1.block[0].weight.grad is not None
    assert model.bottleneck.conv.block[0].weight.grad is not None
    assert model.out_conv.weight.grad is not None


def test_unet_rejects_bad_features():
    with pytest.raises(ValueError):
        UNet(features=[])
    with pytest.raises(ValueError):
        UNet(features=(64, 0, 256, 512))


def test_classifier_head_output_shape():
    head = ClassifierHead(in_features=1024, num_classes=200, dropout=0.5).eval()
    logits = head(torch.randn(2, 1024))
    assert logits.shape == (2, 200)
    assert torch.isfinite(logits).all()


def test_unet_with_classifier_returns_both_logits_and_backpropagates():
    model = UNetWithClassifier(
        in_channels=3, out_channels=1, num_classes=7,
        features=SMALL_FEATURES, classifier_dropout=0.1,
    ).train()
    x = torch.randn(2, 3, 64, 64)
    seg_logits, class_logits = model(x)
    assert seg_logits.shape == (2, 1, 64, 64)
    assert class_logits.shape == (2, 7)
    assert torch.isfinite(seg_logits).all() and torch.isfinite(class_logits).all()

    loss = seg_logits.mean() + class_logits.square().mean()
    loss.backward()
    assert model.unet.enc1.block[0].weight.grad is not None
    assert model.classifier_head.classifier[0].weight.grad is not None
    assert model.unet.out_conv.weight.grad is not None


def test_build_model_factory():
    cfg = Config()
    cfg.model.backbone = "unet"
    cfg.dataset.num_classes = 7
    cfg.model.features = list(SMALL_FEATURES)
    model = build_model(cfg)
    assert isinstance(model, UNetWithClassifier)
    assert model.num_classes == 7
    model.eval()
    with torch.no_grad():
        seg, cls = model(torch.randn(1, 3, 64, 64))
    assert seg.shape == (1, 1, 64, 64)
    assert cls.shape == (1, 7)

    bad = Config()
    bad.model.backbone = "not_a_model"
    with pytest.raises(ValueError):
        build_model(bad)


def test_attention_gate_shape_and_attention_range():
    gate = AttentionGate(gate_channels=16, skip_channels=8, inter_channels=4)
    gate.eval()
    skip = torch.ones(2, 8, 16, 16)
    g = torch.randn(2, 16, 8, 8)  # coarser gate; gets upsampled internally
    with torch.no_grad():
        out = gate(g, skip)
    assert out.shape == skip.shape
    assert torch.isfinite(out).all()
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0 + 1e-6


def test_attention_upblock_and_unet_shapes():
    torch.manual_seed(0)
    up = AttentionUpBlock(in_channels=32, skip_channels=16, out_channels=8, bilinear=True)
    assert up(torch.randn(2, 32, 8, 8), torch.randn(2, 16, 16, 16)).shape == (2, 8, 16, 16)
    up_odd = AttentionUpBlock(32, 16, 8, bilinear=True)
    assert up_odd(torch.randn(1, 32, 8, 8), torch.randn(1, 16, 15, 17)).shape == (1, 8, 15, 17)

    model = AttentionUNet(in_channels=3, out_channels=1, features=SMALL_FEATURES).eval()
    gates = [m for m in model.modules() if isinstance(m, AttentionGate)]
    assert len(gates) == len(SMALL_FEATURES)  # one gate per decoder skip level
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
        logits2, feats = model.forward_with_features(x)
        pooled = model.get_encoder_features(x)
    assert logits.shape == (2, 1, 64, 64)
    assert torch.allclose(logits, logits2)
    assert feats.shape == (2, SMALL_FEATURES[-1] * 2)
    assert torch.allclose(feats, pooled)

    odd = torch.randn(1, 3, 50, 70)
    with torch.no_grad():
        assert model(odd).shape == (1, 1, 50, 70)

    base = UNet(in_channels=3, out_channels=1, features=SMALL_FEATURES)
    assert sum(p.numel() for p in model.parameters()) > sum(p.numel() for p in base.parameters())


def test_attention_unet_with_classifier_and_factory():
    cfg = Config()
    cfg.model.backbone = "attention_unet"
    cfg.dataset.num_classes = 7
    cfg.model.features = list(SMALL_FEATURES)
    model = build_model(cfg)
    assert isinstance(model, AttentionUNetWithClassifier)
    assert isinstance(model.attention_unet, AttentionUNet)
    assert model.classifier_head.in_features == SMALL_FEATURES[-1] * 2

    x = torch.randn(2, 3, 64, 64)
    seg_logits, class_logits = model.train()(x)
    assert seg_logits.shape == (2, 1, 64, 64)
    assert class_logits.shape == (2, 7)
    loss = seg_logits.mean() + class_logits.square().mean()
    loss.backward()
    assert model.attention_unet.enc1.block[0].weight.grad is not None
    assert model.attention_unet.up_blocks[0].attention.W_g[0].weight.grad is not None
    assert model.classifier_head.classifier[0].weight.grad is not None
    assert model.attention_unet.out_conv.weight.grad is not None
