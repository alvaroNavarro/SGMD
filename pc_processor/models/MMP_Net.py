import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet34, resnet50, resnet101, resnet152
        
from .salsanext import SalsaNext

# --------------------------------------------------------
# ResNet Backbone (puede ser ResNet18 / 34 / 50)
# --------------------------------------------------------

class ResNet(nn.Module):
    def __init__(self, in_channels=3, backbone="resnet50", dropout_rate=0.2,
                 pretrained=True):
        super(ResNet, self).__init__()

        # ----------------------------------------------------------------------------- #
        # Encoder
        # ----------------------------------------------------------------------------- #
        if backbone == "resnet34":
            net = resnet34(pretrained)
            self.expansion = 1
        elif backbone == "resnet50":
            net = resnet50(pretrained)
            self.expansion = 4
        elif backbone == "resnet101":
            net = resnet101(pretrained)
            self.expansion = 4
        elif backbone == "resnet152":
            net = resnet152(pretrained)
            self.expansion = 4
        else:
            raise NotImplementedError("invalid backbone: {}".format(backbone))
        
        self.feature_channels = [64 * self.expansion, 128 * self.expansion, 256 * self.expansion, 512 * self.expansion]
        self.backbone_name = backbone

        # Note that we do not downsample for conv1
        # self.conv1 = net.conv1
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=1, padding=3, bias=False)
        if in_channels == 3:
            self.conv1.weight.data = net.conv1.weight.data
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        # dropout
        self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        # pad input to be divisible by 16 = 2 ** 4
        h, w = x.shape[2], x.shape[3]
        # check input size
        if h % 16 != 0 or w % 16 != 0:
            assert False, "invalid input size: {}".format(x.shape)

        # ----------------------------------------------------------------------------- #
        # Encoder
        # ----------------------------------------------------------------------------- #
        # inter_features = []
        conv1_out = self.relu(self.bn1(self.conv1(x)))
        layer1_out = self.layer1(self.maxpool(conv1_out))
        layer2_out = self.layer2(layer1_out)  # downsample
        layer3_out = self.dropout(self.layer3(layer2_out))  # downsample
        layer4_out = self.dropout(self.layer4(layer3_out))  # downsample

        return [layer1_out, layer2_out, layer3_out, layer4_out]


# --------------------------------------------------------
# Cross Attention block
# --------------------------------------------------------

class CrossAttention(nn.Module):
    def __init__(self, dim, dim_kv=None):
        super().__init__()

        dim_kv = dim if dim_kv is None else dim_kv

        self.proj_kv = (
            nn.Conv2d(dim_kv, dim, 1) if dim_kv != dim else nn.Identity()
        )

        self.query = nn.Conv2d(dim, dim, 1)
        self.key   = nn.Conv2d(dim, dim, 1)
        self.value = nn.Conv2d(dim, dim, 1)

        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x_q, x_kv):
        x_kv = self.proj_kv(x_kv)   # ← adapta canal 512 → 256

        B, C, H, W = x_q.shape

        Q = self.query(x_q).reshape(B, C, -1).transpose(1, 2)
        K = self.key(x_kv).reshape(B, C, -1)
        V = self.value(x_kv).reshape(B, C, -1).transpose(1, 2)

        attn = torch.softmax(Q @ K / (C ** 0.5), dim=-1)
        out = attn @ V
        out = out.transpose(1, 2).reshape(B, C, H, W)

        return self.proj(out)


# --------------------------------------------------------
# ASPP block
# --------------------------------------------------------

class ASPP(nn.Module):
    def __init__(self, in_channel=512, depth=256):
        super(ASPP, self).__init__()
        self.mean = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(in_channel, depth, 1, 1)

        self.atrous_block1 = nn.Conv2d(in_channel, depth, 1, 1)
        self.atrous_block6 = nn.Conv2d(
            in_channel, depth, 3, 1, padding=6, dilation=6)
        self.atrous_block12 = nn.Conv2d(
            in_channel, depth, 3, 1, padding=12, dilation=12)
        self.atrous_block18 = nn.Conv2d(
            in_channel, depth, 3, 1, padding=18, dilation=18)

        self.conv_1x1_output = nn.Conv2d(depth * 5, depth, 1, 1)

    def forward(self, x):
        size = x.shape[2:]

        image_features = self.mean(x)
        image_features = self.conv(image_features)
        image_features = F.interpolate(
            image_features, size=size, mode='bilinear')
        atrous_block1 = self.atrous_block1(x)
        atrous_block6 = self.atrous_block6(x)
        atrous_block12 = self.atrous_block12(x)
        atrous_block18 = self.atrous_block18(x)

        net = self.conv_1x1_output(torch.cat([
            image_features, atrous_block1, atrous_block6,
            atrous_block12, atrous_block18], dim=1))
        return net

#-------------------------------------------------------------------
# Attention
#-------------------------------------------------------------------
class Fusin_Attention(nn.Module):
    def __init__(self, channel, ratio=4):
        super(Fusin_Attention, self).__init__()
        self.conv1_spatial = nn.Sequential(
            nn.Conv2d(channel, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1_channel = nn.Conv2d(channel, channel, 1, bias=True)

    def forward(self, x):
        spatial_fusemap = self.conv1_spatial(x) * x

        feat_vec = self.avg_pool(spatial_fusemap)  # b,c,1,1
        feat_vec = nn.Softmax(dim=1)(self.conv1_channel(feat_vec)) * feat_vec.shape[1]  # b,c,1,1

        channel_fusemap = feat_vec * spatial_fusemap # b,c,h,w

        return channel_fusemap

#---------------------------------------------------------------------
# Feature Fusion Attention Module
#---------------------------------------------------------------------
class FFAM(nn.Module):
    def __init__(self, pcd_channels, img_channels):
        super(FFAM, self).__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(pcd_channels + img_channels, pcd_channels,
                      kernel_size=3, padding=1, stride=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(pcd_channels)
        )

        self.pcd_attention = Fusin_Attention(pcd_channels)

    def forward(self, pcd_feature, img_feature):
        cat_feature = torch.cat((pcd_feature, img_feature), dim=1)
        fuse_out = self.fuse_conv(cat_feature)
        att = self.pcd_attention(fuse_out)
        out = att + pcd_feature

        return out

#---------------------------------------------------------------------
# Feature Fusion Attention Module ++
#---------------------------------------------------------------------    
class FFAM_PP(nn.Module):
    def __init__(self, pcd_channels, img_channels, reduction=16):
        super(FFAM_PP, self).__init__()

        # --------- Fusión inicial (igual que antes) ----------
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(pcd_channels + img_channels,
                      pcd_channels,
                      kernel_size=3,
                      padding=1,
                      stride=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(pcd_channels)
        )

        # --------- Atención espacial (A1) ----------
        self.spatial_attention = Fusin_Attention(pcd_channels)

        # --------- Nueva atención global (A2) ----------
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.channel_attention = nn.Sequential(
            nn.Conv2d(pcd_channels,
                      pcd_channels // reduction,
                      kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(pcd_channels // reduction,
                      pcd_channels,
                      kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, pcd_feature, img_feature):

        # 1️⃣ Concatenación
        cat_feature = torch.cat((pcd_feature, img_feature), dim=1)

        # 2️⃣ Fusión convolucional
        fuse_out = self.fuse_conv(cat_feature)

        # 3️⃣ Atención espacial (A1)
        A1 = self.spatial_attention(fuse_out)

        # 4️⃣ Atención global canal-wise (A2)
        pooled = self.global_pool(A1)
        A2 = self.channel_attention(pooled)

        # 5️⃣ Gating jerárquico
        refined = A1 * A2

        # 6️⃣ Residual final (igual que antes)
        out = refined + pcd_feature

        return out    

# --------------------------------------------------------
# SalsaNext with FFAM
#---------------------------------------------------------
class SalsaNextwithFFAM(SalsaNext):
    def __init__(self, in_channels=8, nclasses=20, base_channels=32,
                 img_feature_channels=None, fusion_module="ffam_pp"):
        super(SalsaNextwithFFAM, self).__init__(in_channels=in_channels, base_channels=base_channels, nclasses=nclasses, softmax=True)

        fusion_modules = {
            "ffam": FFAM,
            "ffam_pp": FFAM_PP,
            "ffam++": FFAM_PP,
        }
        fusion_key = fusion_module.lower()
        if fusion_key not in fusion_modules:
            raise ValueError(
                "fusion_module must be one of: ffam, ffam_pp, ffam++"
            )
        fusion_block = fusion_modules[fusion_key]
        self.fusion_module = "ffam_pp" if fusion_key == "ffam++" else fusion_key

        self.fusionblock_1 = fusion_block(self.base_channels * 2, img_feature_channels[0])
        self.fusionblock_2 = fusion_block(self.base_channels * 4, img_feature_channels[1])
        self.fusionblock_3 = fusion_block(self.base_channels * 8, img_feature_channels[2])
        self.fusionblock_4 = fusion_block(self.base_channels * 8, img_feature_channels[3])
        self.aspp = ASPP(self.base_channels * 8, self.base_channels * 8)  # 256,256

    def forward(self, x, img_feature=[]):
        downCntx = self.downCntx(x) 
        downCntx = self.downCntx2(downCntx)  
        downCntx = self.downCntx3(downCntx) 

        down0c, down0b = self.resBlock1(downCntx) 
        down0c = self.fusionblock_1(down0c, img_feature[0])

        down1c, down1b = self.resBlock2(down0c)
        down1c = self.fusionblock_2(down1c, img_feature[1])

        down2c, down2b = self.resBlock3(down1c)
        down2c = self.fusionblock_3(down2c, img_feature[2])

        down3c, down3b = self.resBlock4(down2c)
        down3c = self.fusionblock_4(down3c, img_feature[3])

        down5c = self.aspp(self.resBlock5(down3c))

        up4e = self.upBlock1(down5c, down3b)
        up3e = self.upBlock2(up4e, down2b)
        up2e = self.upBlock3(up3e, down1b)
        up1e = self.upBlock4(up2e, down0b)
        logits = self.logits(up1e)
        if self.softmax:
            logits = F.softmax(logits, dim=1)
        
        return logits, up1e

class RGBDecoder(nn.Module):
    def __init__(self, in_channels=[], nclasses=4, base_channels=64):
        super(RGBDecoder, self).__init__()

        self.up_4a = nn.Sequential(
            nn.Conv2d(in_channels[3], base_channels, 3, padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(base_channels),
            nn.Upsample(scale_factor=2, mode="bilinear")
        )
        self.up_3a = nn.Sequential(
            nn.Conv2d(in_channels[2] + base_channels, base_channels, 3, padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(base_channels),
            nn.Upsample(scale_factor=2, mode="bilinear")

        )
        self.up_2a = nn.Sequential(
            nn.Conv2d(in_channels[1] + base_channels, base_channels, 3, padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(base_channels),
            nn.Upsample(scale_factor=2, mode="bilinear")
        )
        self.up_1a = nn.Sequential(
            nn.Conv2d(in_channels[0] + base_channels, base_channels, 1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(base_channels),
            nn.Upsample(scale_factor=2, mode="bilinear")
        )
        self.conv = nn.Conv2d(base_channels, nclasses, kernel_size=3, padding=1)

    def forward(self, inputs):
        
        up_4a = self.up_4a(inputs[3])
        up_3a = self.up_3a(torch.cat((up_4a, inputs[2]), dim=1))
        up_2a = self.up_2a(torch.cat((up_3a, inputs[1]), dim=1))
        up_1a = self.up_1a(torch.cat((up_2a, inputs[0]), dim=1))
        out = self.conv(up_1a)
        out = F.softmax(out, dim=1)
        return out

# --------------------------------------------------------
# Final Segmentation Head
# --------------------------------------------------------

class SegmentationHead(nn.Module):
    def __init__(self, in_channels=32, mid_channels=64, nclasses=6):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act1 = nn.GELU()

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.act2 = nn.GELU()

        self.conv_out = nn.Conv2d(mid_channels, nclasses, 1)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.conv_out(x)
        return x


# --------------------------------------------------------
# Full Fusion Model
# --------------------------------------------------------

class MultiModalPerceptionNet(nn.Module):
    def __init__(self, pcd_channels=5, img_channels=3, nclasses=20, base_channels=32, 
                 imagenet_pretrained=True, image_backbone="resnet34", softmax=True,
                 fusion_module="ffam_pp"):
        super().__init__()

        # RGB Encoder
        self.camera_stream_encoder = ResNet(
            in_channels=img_channels,
            pretrained=imagenet_pretrained,
            backbone=image_backbone)

        # LiDAR
        self.lidar_encoder = SalsaNextwithFFAM(
            in_channels=pcd_channels, nclasses=nclasses, base_channels=base_channels,
            img_feature_channels=self.camera_stream_encoder.feature_channels,
            fusion_module=fusion_module)
        
        # RGB Decoder
        self.camera_stream_decoder = RGBDecoder(
            self.camera_stream_encoder.feature_channels, 
            nclasses=nclasses, base_channels=self.camera_stream_encoder.expansion*16)

    def forward(self, pcd_feature, img_feature): 
        img_feature = self.camera_stream_encoder(img_feature) 
        lidar_pred, lidar_last_feat = self.lidar_encoder(pcd_feature, img_feature) 
        camera_pred = self.camera_stream_decoder(img_feature) 
        
        return lidar_pred, lidar_last_feat, camera_pred, img_feature
