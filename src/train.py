import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import random
from timm.utils import ModelEmaV2

from model import DetectModel, load_config
from dataset import build_dataloaders, IMAGENET_MEAN, IMAGENET_STD
from loss import JoinLoss
from visualize import Grad_CAM
from v_tsne import tsne_image


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho = 0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho = rho, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        
    @torch.no_grad()
    def first_step(self, zero_grad = False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"]/ (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None : continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w 
                
        if zero_grad : self.zero_grad()
        
    @torch.no_grad()
    def second_step(self, zero_grad = False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None : continue
                p.sub_(self.state[p]["e_w"])
                
        self.base_optimizer.step()
        
        if zero_grad : self.zero_grad()
        
    def _grad_norm(self):
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p = 2)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p = 2
        ) 
        return norm


def save_image(model,image_tensor, epoch, save_dir):
    cam_main = Grad_CAM(model)
    
    mean = np.array(IMAGENET_MEAN, dtype=np.float.32)
    std = np.array(IMAGENET_STD, dtype=np.float.32)
    img_np = image_tensor[0].cpu().permute(1, 2, 0).detach().numpy()
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0.0, 1.0)
    h, w = img_np.shape[:2]
    
    fig, axes = plt.subplots(1, 5, figsize = (20, 4))
    axes[0].imshow(img_np)
    axes[0].set_title(f"Epoch {epoch} - Input", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    keys = ['p4', 'p3', 'p2', 'p1']
    titles = ['P4 (Macro)', 'P3 (Mid)', 'P2 (Edge)', 'P1 (Micro)']
    
    for i, (key, title) in enumerate(zip(keys, titles)):
        cam = cam_main.generate_cam(image_tensor, target_layer=key)
        cam_resized = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        
        axes[i+1].imshow(img_np, alpha = 0.6)
        axes[i+1].imshow(cam_resized, cmap = 'jet', alpha = 0.5)
        axes[i+1].set_title(title, fontsize = 12)
        axes[i+1].axis('off')
        
    fig.tight_layout()
    
    plt.savefig(save_dir / f"epoch_{epoch:03d}.png")
    plt.close(fig)
    
    

def validate_one_epoch(eval_model, val_loader, device, use_bf16, desc = "Val"):
    eval_model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        val_bar = tqdm(val_loader, total=len(val_loader), desc=desc, leave=False)
        for images, labels in val_bar:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs, _, _ = eval_model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    return 100.0 * val_correct / val_total

    
def evaluate_model(model, val_loader, device, class_names, base_dir, weights_name="base_model.pth", cm_name="confusion)matrix.png", use_bf16=False):
    print("\n")
    print("\n")
    
    weights_path = base_dir / "weights" / weights_name
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{device}")
    print(f"Model weights : {weights_path}")
        
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        print("Can't find best_model.pth")
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        val_bar = tqdm(val_loader, desc = "Eval [weights_name]")
        for images, labels in val_bar:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs, _, _ = model(images)
            _, predicted = torch.max(outputs.data, 1)
                
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    print("\n")
    report = classification_report(all_labels, all_preds, target_names = class_names, digits = 4)
    print(report)
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize = (10, 8))
    sns.heatmap(cm, 
                annot = True, fmt = "d", 
                cmap = "Blues",
                xticklabels = class_names, yticklabels = class_names
        )
    plt.title("Confusion Matrix of Pressure Ulcer Classification", fontsize=16, fontweight='bold')
    plt.ylabel("Clinical Grade", fontsize = 12)
    plt.xlabel("Predicted Grade", fontsize = 12)
    plt.tight_layout()

    save_dir = base_dir / "evaluation_results"
    save_dir.mkdir(exist_ok=True)
    cm_save_path = save_dir / "confusion_matrix.png"
    plt.savefig(cm_save_path, dpi = 400)
    plt.close()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_model():
    config = load_config("config.yaml")
    
    seed = config['system'].get('seed', 42)
    set_seed(seed)
    print(f"Seed : {seed}")
    
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / config['system']['data_dir']
    
    accumulation_steps = config['train'].get('accumulation_steps', 1)
    img_size = config['train'].get('img_size', 224)
    only_stages_1_to_4 = config['train'].get('only_stage_1_to_4', False)
    
    #偵測使否有cuda可以使用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = (device.type == 'cuda') and torch.cuda.is_bf16_supported()
    print(f"Device : {device} | AMP bfloat16 : {bf16}")
    print(f"Img Size : {img_size} | Unimodal Only Stage I-IV : {only_stages_1_to_4}")
    
    train_loader, val_loader, class_names = build_dataloaders(
        image_dir=str(data_path),
        batch_size=config['train']['batch_size'],
        val_split=0.2,
        seed = seed
        img_size=img_size
    )
    
    track_images, _ = next(iter(val_loader))
    track_image = track_images[0:1].to(device)
    
    track_dir = base_dir / "history_detect_images"
    track_dir.mkdir(exist_ok=True)
    
    model = DetectModel(config).to(device)
    
    ema_decay = config['train'].get('ema_dsecay', 0.995)
    model_ema = ModelEmaV2(model, decay=ema_decay, device=device)
    
    #Focal Loss 損失函數 & 優化器
    criterion = JoinLoss(alpha = 1.0, gamma = 2.0, lambda_con = 1.0, lambda_uni = 3.0, only_stages_1_to_4=only_stages_1_to_4).to(device)
    
    epochs = config['train']['epochs']
    print(f"Accumulation_steps : {accumulation_steps} | EMA decay : {ema_decay}")
    
    base_lr = config['train']['learning_rate']

    gamma = 0.8

    stage4_params = []
    stage3_params = []
    stage2_params = []
    stage1_stem_params = []

    for name, param in model.backbone.named_parameters():
        if "stages.3" in name:
            stage4_params.append(param)
        elif "stages.2" in name:
            stage3_params.append(param)
        elif "stages.1" in name:
            stage2_params.append(param)
        else:
            stage1_stem_params.append(param)
        
    
    param_groups = [
        {'params' : stage1_stem_params, 'lr' : base_lr * gamma ** 4},
        {'params' : stage2_params, 'lr' : base_lr * (gamma ** 3)},
        {'params' : stage3_params, 'lr' : base_lr * (gamma ** 2)},
        {'params' : stage4_params, 'lr' : base_lr * (gamma ** 1)},

        #FPN的橫向連接層將各層的通道數量統一壓縮或對齊 -> 較大的學習率
        {'params':model.fpn_latlayer4.parameters(), 'lr':base_lr},
        {'params':model.fpn_latlayer3.parameters(), 'lr':base_lr},
        {'params':model.fpn_latlayer2.parameters(), 'lr':base_lr},
        {'params':model.fpn_latlayer1.parameters(), 'lr':base_lr},
        #DCN幫助模型對齊不同解析度之前的幾何形變，過程是初始化的 -> 較大的學習率
        {'params':model.fpn_dcn4.parameters(), 'lr':base_lr},
        {'params':model.fpn_dcn3.parameters(), 'lr':base_lr},
        {'params':model.fpn_dcn2.parameters(), 'lr':base_lr},
        {'params':model.fpn_dcn1.parameters(), 'lr':base_lr},
        #負責將萃取出來的特徵轉換為最終的類別機率輸出
        {'params':model.classifier_head.parameters(), 'lr':base_lr},
        #將特徵降維並投影到一個專門用來計算特徵幾何距離的子空間中
        {'params':model.projection_head.parameters(), 'lr':base_lr}
    ]
    
    base_optimizer = torch.optim.AdamW
    optimizer = SAM(param_groups, 
                    base_optimizer, 
                    lr = base_lr,
                    weight_decay = 1e-2
                )

    #warmup機制
    warmup_epochs = 5
    scheduler1 = LinearLR(optimizer.base_optimizer, start_factor = 0.1, total_iters = warmup_epochs) # 將學習率從原本的10%，線性遞增至100%
    scheduler2 = CosineAnnealingLR(optimizer.base_optimizer, T_max = epochs - warmup_epochs, eta_min = 1e-6) #前期下降慢、中期下降快、後期平緩
    scheduler = SequentialLR(optimizer.base_optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup_epochs]) #warmup排程
    
    best_val_acc = 0.0
    best_ema_acc = 0.0
    
    history_train_loss = []
    history_val_acc = []
    history_cls_loss = []
    history_con_loss = []
    history_uni_loss = []
    history_ema_val_acc = []
    
    for epoch in range(1, epochs + 1):
        
        #Train process
        model.train()
        runnning_loss = 0.0
        running_cls_loss = 0.0
        running_con_loss = 0.0
        running_uni_loss = 0.0
        
        current_lr = optimizer.param_groups[1]['lr']
        
        train_bar = tqdm(
            train_loader, 
            total = len(train_loader), 
            desc = f"Epoch {epoch}/{epochs} [Train, LR: {current_lr:.1e}]"
        )
        
        for step, (images, labels) in enumerate(train_bar):
            images, labels = images.to(device), labels.to(device)
            
            class_out, _ , proj_out = model(images)
            loss, cls_loss, con_loss, uni_loss = criterion(class_out, proj_out, labels)
            
            loss = loss / accumulation_steps
            
            loss.backward()
            
            if (step + 1) % accumulation_steps == 0 or (step + 1) == len(train_loader):
                
                #梯度裁減 (範數限制在5.0以內)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = 5.0)
                
                optimizer.first_step(zero_grad = True)
                
                class_out_2, _, proj_out_2 = model(images)
                loss_2, _, _, _ = criterion(class_out_2, proj_out_2, labels)
                loss_2 = loss_2 / accumulation_steps
                loss_2.backward()
                
                optimizer.second_step(zero_grad = True)
                
            runnning_loss += loss.item() * accumulation_steps
            running_cls_loss += cls_loss.item()
            running_con_loss += con_loss.item()
            running_uni_loss += uni_loss.item()
            
            train_bar.set_postfix({
                'Total' : f"{runnning_loss / (step + 1):.4f}",
                'Cls' : f"{running_cls_loss / (step + 1):.4f}",
                'Con' : f"{running_con_loss / (step + 1):.4f}",
                'Uni' : f"{running_uni_loss / (step + 1):.4f}"
            })

        history_train_loss.append(runnning_loss / len(train_loader)) 
        history_cls_loss.append(running_cls_loss / len(train_loader))
        history_con_loss.append(running_con_loss / len(train_loader))
        history_uni_loss.append(running_uni_loss / len(train_loader))
        
        #Validation process 
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, total = len(val_loader), desc = f"Epoch {epoch}/{epochs} [Val]")
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                
                outputs, _, _ = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        val_acc = 100 * val_correct / val_total
        print(f"Accuracy of validation : {val_acc: 2f}%")
        history_val_acc.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_dir = base_dir / "weights"
            save_dir.mkdir(exist_ok = True)
            torch.save(model.state_dict(), save_dir / "best_model.pth")
            print("The best model is saved in folder weights")
            
        save_image(model, track_image, epoch, track_dir)
        scheduler.step()
            
    plt.figure(figsize = (18, 5))


    #Train Loss curve
    plt.subplot(1, 3, 1)
    plt.plot(range(1, epochs + 1), history_train_loss, marker = 'o', color = 'blue', label = 'Train Loss ')
    plt.title('Total Training Loss', fontsize = 14, fontweight = 'bold')
    plt.xlabel('Epoch', fontsize = 12)
    plt.ylabel('Loss', fontsize = 12)
    plt.grid(True, linestyle = '--', alpha = 0.7)
    plt.legend()
    
    #Loss Comparison curve
    plt.subplot(1, 3, 2)
    plt.plot(range(1, epochs + 1), history_cls_loss, marker = '^', color = 'darkorange', label = 'Classification Loss')
    plt.plot(range(1, epochs + 1), history_con_loss, marker = 'd', color = 'purple', label = 'Ordinal SupCon Loss')
    plt.plot(range(1, epochs + 1), history_uni_loss, marker = 'x', color = 'red', label = 'Unmodal Loss')
    plt.title('Loss Components Breakdown', fontsize = 14, fontweight = 'bold')
    plt.xlabel('Epoch', fontsize = 12)
    plt.ylabel('Loss Value', fontsize = 12)
    plt.grid(True, linestyle = '--', alpha = 0.7)
    plt.legend()

    #Validation Accuracy curve
    plt.subplot(1, 3, 3)
    plt.plot(range(1, epochs + 1), history_val_acc, marker = 's', color = 'green', label = 'Validation Accuracy ')
    plt.title('Validation Accuracy Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize = 12)
    plt.ylabel('Accuracy (%)', fontsize = 12)
    plt.grid(True, linestyle = '--', alpha = 0.7)
    plt.legend()

    plt.tight_layout()
    eval_dir = base_dir / "evaluation_results"
    eval_dir.mkdir(exist_ok = True)
    curve_save_path = eval_dir / "learning_curve.png"
    plt.savefig(curve_save_path, dpi = 400)
    plt.close()
    
    #更新記憶體中的best_model.pth
    weights_path = base_dir / "weights" / "best_model.pth"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location = device))
    
    evaluate_model(model, val_loader, device, class_names, base_dir)
    tsne_image(model, val_loader, device, class_names, base_dir, perplexity = 30, seed = seed)
        
        
if __name__ == "__main__":
    train_model()
                       


