"""
TransUNet: R50-ViT-B/16 hybrid encoder + cascaded-upsampler decoder (Chen et al. 2021), box-prompted input.

    input  [B, 3, S, S]  = [H-alpha, H-alpha, box prompt]   (S multiple of 16; 448 -> 28x28 tokens)
    output [B, 1, S, S]  raw logits

    python model.py      # sanity check at config.IMAGE_SIZE (no weight download)
"""
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

VIT_NAME = "vit_base_r50_s16_224.orig_in21k"     # ImageNet-21k R50+ViT-B/16, the TransUNet encoder


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """x2 bilinear upsample, optional skip concat, two 3x3 convs."""
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c1, self.c2 = ConvBNReLU(cin + cskip, cout), ConvBNReLU(cout, cout)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.c2(self.c1(x))


class TransUNet(nn.Module):
    def __init__(self, img_size=448, in_channels=3, classes=1, pretrained=True):
        super().__init__()
        assert img_size % 16 == 0, "img_size must be a multiple of 16"
        # pretrained pos-embed (14x14 grid) is resampled to img_size/16 by timm when weights load
        self.vit = timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=0,
                                     img_size=img_size, in_chans=in_channels)
        bb = self.vit.patch_embed.backbone                       # ResNetV2-50 (GroupNorm) stem + 3 stages
        self._skips = {}                                         # filled by hooks (do not deepcopy the model)
        for name, mod in (("s2", bb.stem.norm), ("s4", bb.stages[0]), ("s8", bb.stages[1])):
            mod.register_forward_hook(lambda m, i, o, k=name: self._skips.__setitem__(k, o))

        self.head = ConvBNReLU(768, 512)                         # [B, 768, S/16, S/16] -> 512
        self.up1 = UpBlock(512, 512, 256)                        # -> S/8 , skip s8 (512 ch)
        self.up2 = UpBlock(256, 256, 128)                        # -> S/4 , skip s4 (256 ch)
        self.up3 = UpBlock(128, 64, 64)                          # -> S/2 , skip s2 (64 ch)
        self.up4 = UpBlock(64, 0, 16)                            # -> S   , no skip
        self.seg = nn.Conv2d(16, classes, 3, padding=1)

    def forward(self, x):                                        # x [B, 3, S, S]
        B, _, H, W = x.shape
        self._skips.clear()
        tok = self.vit.forward_features(x)                       # [B, 1+N, 768]
        tok = tok[:, self.vit.num_prefix_tokens:]                # [B, N, 768]  (drop cls token)
        f = tok.transpose(1, 2).reshape(B, -1, H // 16, W // 16) # [B, 768, S/16, S/16]
        s = self._skips
        y = self.head(f)
        y = self.up1(y, s["s8"])                                 # [B, 256, S/8,  S/8]
        y = self.up2(y, s["s4"])                                 # [B, 128, S/4,  S/4]
        y = self.up3(y, s["s2"])                                 # [B,  64, S/2,  S/2]
        y = self.up4(y)                                          # [B,  16, S,    S]
        self._skips.clear()
        return self.seg(y)                                       # [B, classes, S, S]

    def decoder_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("vit.")]

    def encoder_groups(self, n_groups=12):
        """Forward-ordered encoder param groups: 0 = ResNet stem ... last = final ViT blocks + norm."""
        v, bb = self.vit, self.vit.patch_embed.backbone
        extra = [p for p in (v.pos_embed, v.cls_token) if p is not None]
        units = ([list(bb.stem.parameters())] + [list(s.parameters()) for s in bb.stages]
                 + [list(v.patch_embed.proj.parameters()), extra]
                 + [list(b.parameters()) for b in v.blocks] + [list(v.norm.parameters())])
        units = [u for u in units if u]
        return [[p for i in c for p in units[i]] for c in np.array_split(np.arange(len(units)), n_groups)]


def build_model(img_size=448, in_channels=3, classes=1, pretrained=True):
    return TransUNet(img_size, in_channels, classes, pretrained)


def sanity_check(size=448, batch=4, device=None):
    """Forward/backward on random data, skip shapes, group coverage, peak VRAM. Returns (ok, message)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        model = build_model(size, pretrained=False).to(device).train()
        x = torch.randn(batch, 3, size, size, device=device)                    # [B, 3, S, S]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x)                                                      # [B, 1, S, S]
        if tuple(out.shape) != (batch, 1, size, size):
            return False, f"bad output shape {tuple(out.shape)}"
        if not torch.isfinite(out.float()).all():
            return False, "non-finite output"
        out.float().mean().backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None and not n.startswith("vit.head")]
        if missing:
            return False, f"{len(missing)} params without grad, e.g. {missing[0]}"
        groups = model.encoder_groups(12)
        covered = {id(p) for g in groups for p in g}
        enc = {id(p) for p in model.vit.parameters()}
        if covered != enc:
            return False, f"encoder groups cover {len(covered)}/{len(enc)} encoder tensors"
        n_enc = sum(p.numel() for p in model.vit.parameters()) / 1e6
        n_dec = sum(p.numel() for p in model.decoder_params()) / 1e6
        mem = f", peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB (batch {batch})" if device.type == "cuda" else ""
        return True, f"out {tuple(out.shape)}, encoder {n_enc:.1f}M + decoder {n_dec:.1f}M params, {len(groups)} groups{mem}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    import config as C
    ok, msg = sanity_check(C.IMAGE_SIZE)
    print(f"[{'PASS' if ok else 'FAIL'}] transunet @ {C.IMAGE_SIZE}: {msg}")