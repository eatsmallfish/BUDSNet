import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import warnings
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from torchvision.ops import DeformConv2d
from torch.utils.checkpoint import checkpoint
import math

from .PVT_V2_b2 import pvt_v2_b2

warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class FSDC(nn.Module):
    def __init__(self, in_channels=512, out_channels=256, cache_size=10):
        super().__init__()
        self.in_channels = in_channels

        self.mask_cache = {}
        self.cache_size = cache_size

        self.freq_encoder = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels // 2, 1),
            nn.BatchNorm2d(in_channels // 2),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, in_channels, 3, padding=1),
            nn.Sigmoid()
        )

        self.offset_gen = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1),
            nn.BatchNorm2d(in_channels // 4),
            nn.GELU(),
            nn.Conv2d(in_channels // 4, 18, 3, padding=1)
        )

        self.deform_conv = DeformConv2d(
            in_channels, in_channels, kernel_size=3, padding=1, groups=1
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.Sigmoid()
        )

        self.freq_proj = nn.Conv2d(in_channels, in_channels, 1)

        self.out_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def get_frequency_masks(self, H, W, device, cutoff=0.25, sigma=0.05):
        cache_key = (H, W, cutoff, sigma, device)

        if cache_key in self.mask_cache:
            return self.mask_cache[cache_key]

        fy = torch.fft.fftfreq(H, device=device).view(H, 1)
        fx = torch.fft.fftfreq(W, device=device).view(1, W)
        radius = torch.sqrt(fx ** 2 + fy ** 2)

        sigma_safe = max(sigma, 1e-6)

        low_mask = torch.where(
            radius <= cutoff,
            torch.ones_like(radius),
            torch.exp(-0.5 * ((radius - cutoff) / sigma_safe) ** 2)
        )

        high_mask = 1.0 - low_mask

        masks = (
            low_mask.unsqueeze(0).unsqueeze(0),
            high_mask.unsqueeze(0).unsqueeze(0)
        )

        if len(self.mask_cache) >= self.cache_size:
            self.mask_cache.clear()

        self.mask_cache[cache_key] = masks

        return masks

    def forward(self, x):
        B, C, H, W = x.shape
        orig_dtype = x.dtype

        x_fp32 = x.to(torch.float32)

        fft_complex = torch.fft.fft2(x_fp32, norm='ortho')
        low_mask, high_mask = self.get_frequency_masks(H, W, x.device)

        x_low = torch.fft.ifft2(
            fft_complex * low_mask, norm='ortho'
        ).real.to(orig_dtype).contiguous()

        x_high = torch.fft.ifft2(
            fft_complex * high_mask, norm='ortho'
        ).real.to(orig_dtype).contiguous()

        spectrum_cat = torch.cat([x_low, x_high], dim=1)

        spectral_token = self.freq_encoder(spectrum_cat)

        offset = self.offset_gen(spectral_token)

        high_energy_spatial = torch.mean(torch.abs(x_high), dim=1, keepdim=True)

        high_energy_spatial = high_energy_spatial / (
                torch.mean(high_energy_spatial, dim=[2, 3], keepdim=True) + 1e-6
        )

        high_energy_spatial = torch.clamp(high_energy_spatial, max=5.0)

        energy_scaled_offset = offset * (1.0 + torch.log1p(high_energy_spatial))

        offset = torch.tanh(energy_scaled_offset) * 2.0

        deform_feat = self.deform_conv(x, offset)

        gate = self.spatial_gate(x_high)

        enhanced_detail = deform_feat * gate

        out = deform_feat + self.freq_proj(enhanced_detail)

        out = self.out_proj(out)

        return out


class ConvBNReLU(nn.Module):

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SSU(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False)
        )

    def forward(self, x):
        return x + self.gamma * self.net(x)


class UGF(nn.Module):

    def __init__(self, in_ch_s, in_ch_d, out_ch):
        super().__init__()
        # 1. 基础对齐
        self.align_s = ConvBNReLU(in_ch_s, out_ch, k=1, p=0)
        self.align_d = ConvBNReLU(in_ch_d, out_ch, k=1, p=0)

        self.shallow_conf_estimator = nn.Conv2d(out_ch, 1, kernel_size=3, padding=1)

        self.amb_evolver = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.init_amb_head = nn.Sequential(
            nn.Conv2d(out_ch, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.ssu = SSU(out_ch)

        self.refine = ConvBNReLU(out_ch, out_ch, k=3, p=1)

    def forward(self, F_s, F_d, U_prev=None):
        F_d_up = F.interpolate(F_d, size=F_s.shape[2:], mode='bilinear', align_corners=False)
        F_s_aligned = self.align_s(F_s)
        F_d_aligned = self.align_d(F_d_up)

        if U_prev is not None:
            U_prev = U_prev.detach()
            U_prev_up = F.interpolate(U_prev, size=F_s.shape[2:], mode='bilinear', align_corners=False)

            s_conf = torch.sigmoid(self.shallow_conf_estimator(F_s_aligned))

            s_amb = 1.0 - s_conf
            M_amb = self.amb_evolver(torch.cat([U_prev_up, s_amb], dim=1))
        else:
            M_amb = self.init_amb_head(F_s_aligned + F_d_aligned)

        X_fused = F_s_aligned * M_amb + F_d_aligned * (1.0 - M_amb)

        X_denoised = self.ssu(X_fused)

        F_out = self.refine(X_denoised + F_d_aligned)

        return F_out, M_amb


class UncertaintyDynamicHead(nn.Module):

    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes

        self.cls_head = nn.Conv2d(in_channels, num_classes, 1)

        self.boundary_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1),
            nn.BatchNorm2d(in_channels // 4),
            nn.GELU(),
            nn.Conv2d(in_channels // 4, 1, 1)
        )

        self.channel_mod = nn.Sequential(
            nn.Conv2d(1, in_channels // 4, 1),
            nn.BatchNorm2d(in_channels // 4),
            nn.GELU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )

        self.spatial_mod = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1),
            nn.Sigmoid()
        )

        self.offset_predictor = nn.Sequential(
            nn.Conv2d(1, 18, kernel_size=3, padding=1),
            nn.Tanh()
        )

        self.dynamic_conv = DeformConv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels
        )

        self.pwconv = nn.Conv2d(in_channels, in_channels, 1)

    def compute_uncertainty(self, x):
        logits = self.cls_head(x)
        prob = F.softmax(logits, dim=1)

        entropy = -torch.sum(
            prob * torch.log(prob + 1e-8),
            dim=1,
            keepdim=True
        )

        U_map = entropy / math.log(self.num_classes)

        return U_map, logits

    def forward(self, x):
        U_map, logits_pre = self.compute_uncertainty(x)

        B_pred = self.boundary_head(x)

        ch_mod = self.channel_mod(U_map)
        sp_mod = self.spatial_mod(U_map)
        x_mod = x * ch_mod * sp_mod
        offset = self.offset_predictor(U_map) * 3.0
        out = self.dynamic_conv(x_mod, offset)

        out = self.pwconv(out) + x

        logits_final = self.cls_head(out)

        return logits_final, B_pred, U_map


class BUDSDecoderBlock(nn.Module):
    def __init__(self, in_channels_s, in_channels_d, out_channels):
        super().__init__()
        self.ugf = UGF(in_ch_s=in_channels_s, in_ch_d=in_channels_d, out_ch=out_channels)

    def forward(self, F_s, F_d, U_prev=None):
        out, u_out = self.ugf(F_s, F_d, U_prev)
        return out, u_out


class BUDSNetDecoder(nn.Module):
    def __init__(self, encoder_channels=(64, 128, 320, 512), decode_channels=256):
        super(BUDSNetDecoder, self).__init__()

        self.decode_channels = decode_channels

        self.block3 = BUDSDecoderBlock(in_channels_s=encoder_channels[2], in_channels_d=decode_channels,
                                       out_channels=decode_channels)

        self.block2 = BUDSDecoderBlock(in_channels_s=encoder_channels[1], in_channels_d=decode_channels,
                                       out_channels=decode_channels)

        self.block1 = BUDSDecoderBlock(in_channels_s=encoder_channels[0], in_channels_d=decode_channels,
                                       out_channels=decode_channels)

        self.init_weight()

    def forward(self, c1, c2, c3, e4):

        d3, u3 = self.block3(F_s=c3, F_d=e4, U_prev=None)
        d2, u2 = self.block2(F_s=c2, F_d=d3, U_prev=u3.detach())
        d1, u1 = self.block1(F_s=c1, F_d=d2, U_prev=u2.detach())

        return d1, [u3, u2, u1]

    def init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class UNetFormer(nn.Module):
    def __init__(self,
                 decode_channels=256,
                 backbone_name='pvt_v2_b2',
                 pretrained=True,
                 pretrained_path=None,
                 num_classes=6):
        super().__init__()

        if backbone_name == 'pvt_v2_b2':
            self.backbone = pvt_v2_b2(pretrained=False)
            if pretrained and pretrained_path:
                self.load_backbone_weights(pretrained_path)
            encoder_channels = (64, 128, 320, 512)
        else:
            self.backbone = timm.create_model(
                backbone_name,
                features_only=True,
                out_indices=(1, 2, 3, 4),
                pretrained=pretrained
            )
            encoder_channels = self.backbone.feature_info.channels()

        self.fsdc = FSDC(in_channels=encoder_channels[3], out_channels=decode_channels)

        self.decoder = BUDSNetDecoder(
            encoder_channels=encoder_channels,
            decode_channels=decode_channels
        )

        self.segmentation_head = UncertaintyDynamicHead(
            in_channels=decode_channels,
            num_classes=num_classes
        )

    def load_backbone_weights(self, pretrained_path):
        print(f"Loading pretrained weights from: {pretrained_path}")
        try:
            state_dict = torch.load(pretrained_path, map_location='cpu')
            if 'backbone' in state_dict:
                state_dict = state_dict['backbone']
            elif 'model' in state_dict:
                state_dict = state_dict['model']

            msg = self.backbone.load_state_dict(state_dict, strict=False)
            print(f"Pretrained weights loaded: {msg}")
        except Exception as e:
            print(f"Error loading pretrained weights: {e}")

    def forward(self, x):
        h, w = x.size()[-2:]

        if hasattr(self.backbone, 'forward_features'):
            features = self.backbone.forward_features(x)
            res1, res2, res3, res4 = features
        else:
            res1, res2, res3, res4 = self.backbone(x)

        e4 = self.fsdc(res4)

        d1, u_list = self.decoder(c1=res1, c2=res2, c3=res3, e4=e4)

        if self.training:
            logits, b_pred, u_map = self.segmentation_head(d1)

            logits = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
            b_pred = F.interpolate(b_pred, size=(h, w), mode='bilinear', align_corners=False)
            u_map = F.interpolate(u_map, size=(h, w), mode='bilinear', align_corners=False)

            return logits, b_pred, u_map, u_list

        else:
            logits, _, _ = self.segmentation_head(d1)
            logits = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
            return logits
