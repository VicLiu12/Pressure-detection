import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import torchvision.ops as ops
import timm

def load_config(config_name = "config.yaml"):
    base_dir = Path(__file__).resolve().parent.parent
    config_path = base_dir / config_name
    
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)
  

class DeformableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size = 3, padding = 1, stride = 1):
        super(DeformableConvBlock, self).__init__()
        
        #offset_conv預測每個採樣點偏移多少與權重遮罩
        self.offset_conv = nn.Conv2d(
            in_channels,
            3 * kernel_size * kernel_size,
            kernel_size = kernel_size,
            padding = padding,
            stride = stride
        )
        
        nn.init.constant_(self.offset_conv.weight, 0.)
        nn.init.constant_(self.offset_conv.bias, 0.)

        #Torchvision中的C++優化層
        self.deform_conv = ops.DeformConv2d(
            in_channels,
            out_channels,
            kernel_size = kernel_size,
            padding = padding,
            stride = stride
        )
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace = True)
        
    def forward(self, x):
        #強制在 FP32 下執行，避免開啟 bfloat16 混合精度時 DeformConv2d 不支援而報錯
        with torch.amp.autocast(device_type=x.device.type, enabled = False):
            x_fp32 = x.float()
            out = self.offset_conv(x_fp32)
            o1, o2, mask = torch.chunk(out, 3, dim = 1)
            offset = torch.cat((o1, o2), dim = 1)
            mask = torch.sigmoid(mask)
            
            x_out = self.deform_conv(x_fp32, offset, mask)
            x_out = self.bn(x_out)
            x_out = self.act(x_out)
        return x_out
                    
       
       
class DetectModel(nn.Module):
    def __init__(self, config):
        super(DetectModel, self).__init__()
        
        model_name = config['model']['name']
        num_classes = config['system']['num_classes']
        pretrained = config['model']['pretrained']
        
        if model_name.startswith("convnextv2"):
            self.backbone = timm.create_model(model_name, pretrained = pretrained, features_only = True)
            # convnextv2_tiny 為 [96, 192, 384, 768]
            channels = self.backbone.feature_info.channels()

            #FPN 轉換
            self.fpn_latlayer4 = nn.Conv2d(channels[3], 256, kernel_size=1)
            self.fpn_latlayer3 = nn.Conv2d(channels[2], 256, kernel_size=1)
            self.fpn_latlayer2 = nn.Conv2d(channels[1], 256, kernel_size=1)
            self.fpn_latlayer1 = nn.Conv2d(channels[0], 256, kernel_size=1)
            
            #可變形卷積
            self.fpn_dcn4 = DeformableConvBlock(256, 256)
            self.fpn_dcn3 = DeformableConvBlock(256, 256)
            self.fpn_dcn2 = DeformableConvBlock(256, 256)
            self.fpn_dcn1 = DeformableConvBlock(256, 256)
             
            
            self.global_pool = nn.AdaptiveAvgPool2d(1)
            
            self.holographic_dim = 1024
            #特徵分類頭
            self.classifier_head = nn.Linear(self.holographic_dim, num_classes)
            
            #階層對比頭
            self.projection_head = nn.Sequential(
                nn.Linear(self.holographic_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace = True),
                nn.Linear(512, 128)
            )
        
        else :
            raise ValueError("Model ERROR")

  
    def forward(self, x):      
        features = self.backbone(x)
        c1, c2, c3, c4 = features[0], features[1], features[2], features[3]
        
        p4 = self.fpn_latlayer4(c4)
        p4 = self.fpn_dcn4(p4)
        p4_upsampled = F.interpolate(p4, size = c3.shape[2:], mode = 'bilinear', align_corners = False)
        
        p3 = self.fpn_latlayer3(c3) + p4_upsampled
        p3 = self.fpn_dcn3(p3)
        p3_upsampled = F.interpolate(p3, size = c2.shape[2:], mode = 'bilinear', align_corners = False)
        
        p2 = self.fpn_latlayer2(c2) + p3_upsampled
        p2 = self.fpn_dcn2(p2)
        p2_upsampled = F.interpolate(p2, size = c1.shape[2:], mode = 'bilinear', align_corners = False)
        
        p1 = self.fpn_latlayer1(c1) + p2_upsampled
        p1 = self.fpn_dcn1(p1)
        
        fused_features = {
            'p4' : p4,
            'p3' : p3,
            'p2' : p2,
            'p1' : p1
        }
        
        pool_p4 = self.global_pool(p4).flatten(1)
        pool_p3 = self.global_pool(p3).flatten(1)
        pool_p2 = self.global_pool(p2).flatten(1)
        pool_p1 = self.global_pool(p1).flatten(1)
        
        holographic_vector = torch.cat([pool_p4, pool_p3, pool_p2, pool_p1], dim = 1)
        
        #分類結果
        classification_result = self.classifier_head(holographic_vector)

        projected_feature = self.projection_head(holographic_vector)
        projected_feature = F.normalize(projected_feature, p=2, dim=1)
        
        return classification_result, fused_features, projected_feature
    
if __name__ == "__main__":
    config = load_config("config.yaml")
    config['model']['name'] = 'convnextv2_tiny'
    
    model = DetectModel(config)
    print(f"載入模型 : {config['model']['name']}")
    
    test_input = torch.randn(config['train']['batch_size'], 3, 224, 224)
    
    output_class, output_feature, output_proj = model(test_input)
    
    print(f"輸入維度 : {test_input.shape}")
    print(f"輸出維度 : {output_class.shape} (Batch Size, 類別數)")
    print(f"對比投影維度 : {output_proj.shape} (Batch Size, 空間維度)")
    print("特徵圖輸出維度 : ")
    for layer, f_map in output_feature.items():
        print(f" {layer} 維度 : {f_map.shape}")



