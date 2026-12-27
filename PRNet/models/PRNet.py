import torch
import torch.nn as nn
import torch.nn.functional as F
from .TransNext_Backbone import DropPath, transnext_micro


class MisalignmentRobustEdge(nn.Module):
    def __init__(self, in_channels):
        super(MisalignmentRobustEdge, self).__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.support_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.support_proj = nn.Sequential(nn.Conv2d(1, 1, 1), nn.Sigmoid())
        self.feature_proj = nn.Sequential(
            nn.Conv2d(1, in_channels, 1), nn.BatchNorm2d(in_channels), nn.Sigmoid()
        )

    def get_edge(self, x):
        diff = torch.abs(self.max_pool(x) - self.avg_pool(x))
        return torch.norm(diff, p=2, dim=1, keepdim=True)

    def forward(self, r_feat, d_feat):
        e_rgb = self.get_edge(r_feat)
        e_depth = self.get_edge(d_feat)
        e_depth_support = self.support_pool(e_depth)
        support_weight = self.support_proj(e_depth_support)
        e_guide_depth = e_rgb * support_weight
        e_guide_rgb = e_rgb * support_weight
        att_rgb = self.feature_proj(e_guide_rgb)
        att_depth = self.feature_proj(e_guide_depth)
        return att_rgb, att_depth


class BiSFEM(nn.Module):
    def __init__(self, in_channels):
        super(BiSFEM, self).__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )
        self.proj_rgb = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.proj_depth = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)

    def forward(self, r, d):
        interaction = r * d
        cat_feat = torch.cat([r, d, interaction], dim=1)
        shared_feat = self.reduce(cat_feat)
        shared_feat = self.context_encoder(shared_feat)
        r_out = r + self.proj_rgb(shared_feat)
        d_out = d + self.proj_depth(shared_feat)
        return r_out, d_out


class GCM(nn.Module):
    def __init__(self, dim, num_tokens=16):
        super(GCM, self).__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        self.token_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d((int(num_tokens**0.5), int(num_tokens**0.5))),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
        )
        self.token_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.token_norm = nn.LayerNorm(dim)
        self.project = nn.Conv2d(dim, dim, 1)
        self.norm_end = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = self.token_gen(x).flatten(2).transpose(1, 2)
        attn_out, _ = self.token_attn(tokens, tokens, tokens)
        tokens = self.token_norm(tokens + attn_out)
        x_flat = x.flatten(2).transpose(1, 2)
        sim = torch.matmul(x_flat, tokens.transpose(1, 2))
        attn = F.softmax(sim / (self.dim**0.5), dim=-1)
        global_feat = torch.matmul(attn, tokens)
        global_feat = global_feat.transpose(1, 2).reshape(b, c, h, w)
        out = x + self.project(global_feat)
        return self.act(self.norm_end(out))


def conv3x3_bn_relu(in_planes, out_planes, k=3, s=1, p=1, b=False):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=k, stride=s, padding=p, bias=b),
        nn.BatchNorm2d(out_planes),
        nn.GELU(),
    )


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DWConv(nn.Module):
    def __init__(self, in_plane, out_plane):
        super(DWConv, self).__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_plane,
            out_channels=in_plane,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=in_plane,
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_plane, out_channels=out_plane, kernel_size=1, stride=1, padding=0, groups=1
        )
        self.bn = nn.BatchNorm2d(out_plane)
        self.relu = nn.ReLU(out_plane)

    def forward(self, x):
        x = self.depth_conv(x)
        x = self.point_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DAM(nn.Module):
    def __init__(self):
        super(DAM, self).__init__()
        self.levels = [1, 2, 4]
        self.total_dim = 2 * 3 * sum([k * k for k in self.levels])
        self.fc_channel = nn.Sequential(
            nn.Linear(self.total_dim, 64, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=7, padding=3, bias=False), nn.BatchNorm2d(2), nn.Sigmoid()
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=1, bias=False), nn.BatchNorm2d(2), nn.ReLU(inplace=True)
        )
        self.projection = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
        self.bn_end = nn.BatchNorm2d(3)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 2.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, raw, pseudo):
        x_in = torch.cat([raw, pseudo], dim=1)
        b, c, h, w = x_in.size()
        stats_list = []
        for k in self.levels:
            avg_pool = F.adaptive_avg_pool2d(x_in, (k, k)).view(b, c, -1)
            max_pool = F.adaptive_max_pool2d(x_in, (k, k)).view(b, c, -1)
            x_sq = x_in.pow(2)
            avg_sq = F.adaptive_avg_pool2d(x_sq, (k, k)).view(b, c, -1)
            var = F.relu(avg_sq - avg_pool.pow(2))
            std_pool = torch.sqrt(var + 1e-6)
            stats = torch.cat([avg_pool, max_pool, std_pool], dim=2)
            stats_list.append(stats)
        stats_all = torch.cat(stats_list, dim=2)
        stats_vec = stats_all.view(b, -1)
        w_channel = self.fc_channel(stats_vec).view(b, c, 1, 1)
        w_spatial = self.spatial_gate(x_in)
        x_gated = x_in * w_channel * w_spatial
        out = self.bottleneck(x_gated)
        out = self.projection(out)
        out = self.bn_end(out)
        return out


class PRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.manifold_adapter = DAM()
        self.rgb_swin = transnext_micro(img_size=384, pretrain_size=384)
        self.depth_swin = transnext_micro(img_size=384, pretrain_size=384)
        c1, c2, c3, c4 = self.rgb_swin.embed_dims
        self.fuse_enhance1 = fuse_enhance(c4)
        self.fuse_enhance2 = fuse_enhance(c3)
        self.fuse_enhance3 = fuse_enhance(c2)
        self.fuse_enhance4 = fuse_enhance(c1)

        self.edge_guide_c1 = MisalignmentRobustEdge(c1)
        self.edge_guide_c2 = MisalignmentRobustEdge(c2)

        self.bi_sfem_c4 = BiSFEM(c4)
        self.bi_sfem_c3 = BiSFEM(c3)

        self.CA_SA_Enhance_1 = CoordAtt(c4 * 2, c4 * 2)
        self.CA_SA_Enhance_2 = CoordAtt(c3 * 2, c3 * 2)
        self.CA_SA_Enhance_3 = CoordAtt(c2 * 2, c2 * 2)
        self.CA_SA_Enhance_4 = CoordAtt(c1 * 2, c1 * 2)

        self.FA_Block2 = LRU(dim=c2)
        self.FA_Block3 = LRU(dim=c1)
        self.FA_Block4 = LRU(dim=c1 // 2)

        self.TR_Block2 = GCM(dim=c2)
        self.TR_Block3 = GCM(dim=c1)
        self.TR_Block4 = GCM(dim=c1 // 2)

        self.deconv_layer_1 = nn.Sequential(
            nn.Conv2d(c4, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.GELU(), self.upsample2
        )
        self.deconv_layer_2 = nn.Sequential(
            nn.Conv2d(c3 * 2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            self.upsample2,
        )
        self.deconv_layer_3 = nn.Sequential(
            nn.Conv2d(c2 * 2, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            self.upsample2,
        )
        self.deconv_layer_4 = nn.Sequential(
            nn.Conv2d(c1 * 2, c1 // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1 // 2),
            nn.GELU(),
            self.upsample2,
        )

        self.predict_layer_1 = nn.Sequential(
            nn.Conv2d(c1 // 2, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            self.upsample2,
            nn.Conv2d(32, 1, 3, padding=1, bias=True),
        )
        self.predtrans2 = nn.Conv2d(c1, 1, kernel_size=3, padding=1)
        self.predtrans3 = nn.Conv2d(c2, 1, kernel_size=3, padding=1)
        self.predtrans4 = nn.Conv2d(c3, 1, kernel_size=3, padding=1)

        self.dwc3 = conv3x3_bn_relu(c2, c1)
        self.dwc2 = conv3x3_bn_relu(c3, c2)
        self.dwc1 = conv3x3_bn_relu(c4, c3)

        self.dwcon_1 = conv3x3_bn_relu(c4 * 2, c4)
        self.dwcon_2 = conv3x3_bn_relu(c3 * 2, c3)
        self.dwcon_3 = conv3x3_bn_relu(c2 * 2, c2)
        self.dwcon_4 = conv3x3_bn_relu(c1 * 2, c1)

    def forward(self, x, d_raw, d_pseudo):
        depth = self.manifold_adapter(d_raw.clamp(0, 1), d_pseudo.clamp(0, 1))
        rgb_list = self.rgb_swin(x)
        depth_list = self.depth_swin(depth)
        r4, r3, r2, r1 = rgb_list[0], rgb_list[1], rgb_list[2], rgb_list[3]
        d4, d3, d2, d1 = depth_list[0], depth_list[1], depth_list[2], depth_list[3]

        r1, d1 = self.fuse_enhance1(r1, d1)
        r2, d2 = self.fuse_enhance2(r2, d2)
        r3, d3 = self.fuse_enhance3(r3, d3)
        r4, d4 = self.fuse_enhance4(r4, d4)
        r1, d1 = self.bi_sfem_c4(r1, d1)
        r2, d2 = self.bi_sfem_c3(r2, d2)
        att_r3, att_d3 = self.edge_guide_c2(r3, d3)
        r3 = r3 + r3 * att_r3
        d3 = d3 + d3 * att_d3
        att_r4, att_d4 = self.edge_guide_c1(r4, d4)
        r4 = r4 + r4 * att_r4
        d4 = d4 + d4 * att_d4
        r3_up = F.interpolate(self.dwc3(r3), size=r4.shape[2:], mode="bilinear")
        r2_up = F.interpolate(self.dwc2(r2), size=r3.shape[2:], mode="bilinear")
        r1_up = F.interpolate(self.dwc1(r1), size=r2.shape[2:], mode="bilinear")

        d3_up = F.interpolate(self.dwc3(d3), size=d4.shape[2:], mode="bilinear")
        d2_up = F.interpolate(self.dwc2(d2), size=d3.shape[2:], mode="bilinear")
        d1_up = F.interpolate(self.dwc1(d1), size=d2.shape[2:], mode="bilinear")

        r1_con = self.dwcon_1(torch.cat((r1, r1), 1))
        d1_con = self.dwcon_1(torch.cat((d1, d1), 1))
        r2_con = self.dwcon_2(torch.cat((r2, r1_up), 1))
        d2_con = self.dwcon_2(torch.cat((d2, d1_up), 1))
        r3_con = self.dwcon_3(torch.cat((r3, r2_up), 1))
        d3_con = self.dwcon_3(torch.cat((d3, d2_up), 1))
        r4_con = self.dwcon_4(torch.cat((r4, r3_up), 1))
        d4_con = self.dwcon_4(torch.cat((d4, d3_up), 1))
        xf_1 = self.CA_SA_Enhance_1(r1_con, d1_con)
        xf_2 = self.CA_SA_Enhance_2(r2_con, d2_con)
        xf_3 = self.CA_SA_Enhance_3(r3_con, d3_con)
        xf_4 = self.CA_SA_Enhance_4(r4_con, d4_con)
        df_f_1 = self.deconv_layer_1(xf_1)
        df_f_2 = self.deconv_layer_2(torch.cat((df_f_1, xf_2), 1))
        df_f_2 = self.FA_Block2(df_f_2)
        df_f_2 = self.TR_Block2(df_f_2)

        df_f_3 = self.deconv_layer_3(torch.cat((df_f_2, xf_3), 1))
        df_f_3 = self.FA_Block3(df_f_3)
        df_f_3 = self.TR_Block3(df_f_3)

        df_f_4 = self.deconv_layer_4(torch.cat((df_f_3, xf_4), 1))
        df_f_4 = self.FA_Block4(df_f_4)
        df_f_4 = self.TR_Block4(df_f_4)

        y1 = self.predict_layer_1(df_f_4)
        target_size = x.shape[2:]
        if y1.shape[2:] != target_size:
            y1 = F.interpolate(y1, size=target_size, mode="bilinear")
        y2 = F.interpolate(self.predtrans2(df_f_3), size=target_size, mode="bilinear")
        y3 = F.interpolate(self.predtrans3(df_f_2), size=target_size, mode="bilinear")
        y4 = F.interpolate(self.predtrans4(df_f_1), size=target_size, mode="bilinear")
        return y1, y2, y3, y4


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class SA_Enhance(nn.Module):
    def __init__(self, kernel_size=7):
        super(SA_Enhance, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = self.conv1(max_out)
        return self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_end = nn.Conv2d(oup, oup // 2, kernel_size=1, stride=1, padding=0)
        self.self_SA_Enhance = SA_Enhance()

    def forward(self, rgb, depth):
        x = torch.cat((rgb, depth), dim=1)
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        a_w = self.conv_w(x_w.permute(0, 1, 3, 2)).sigmoid()
        a_h = self.conv_h(x_h).sigmoid()
        out = x.mul(self.self_SA_Enhance(x * a_w * a_h))
        return self.conv_end(out)


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(normalized_shape), requires_grad=True)
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            mean = x.mean(1, keepdim=True)
            var = (x - mean).pow(2).mean(1, keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            return self.weight[:, None, None] * x + self.bias[:, None, None]


class LRU(nn.Module):
    def __init__(self, dim, drop_rate=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim,)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_rate) if drop_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return shortcut + self.drop_path(x)


class fuse_enhance(nn.Module):
    def __init__(self, infeature):
        super(fuse_enhance, self).__init__()
        self.depth_channel_attention = ChannelAttention(infeature)
        self.rgb_channel_attention = ChannelAttention(infeature)
        self.rd_spatial_attention = SpatialAttention()

    def forward(self, r, d):
        mul_fuse = r * d
        sa = self.rd_spatial_attention(mul_fuse)
        r_f = r * sa
        d_f = d * sa
        r_ca = self.rgb_channel_attention(r_f)
        d_ca = self.depth_channel_attention(d_f)
        r_spatial_out = r * r_ca + r
        d_spatial_out = d * d_ca + d
        return r_spatial_out, d_spatial_out


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(max_out))
