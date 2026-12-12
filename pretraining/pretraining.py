import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm
import timm
from timm.models.vision_transformer import Block

# ================================================================
# 0. CONFIGURATION & HYPERPARAMETERS
# ================================================================
SEED = 42

PRETRAIN_DIR = "/Users/mac/Desktop/ASTU/Datasets/Pretraining/pretraining_set"
OUTPUT_DIR = "mae_byol_more_mae"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RECON_DIR = os.path.join(OUTPUT_DIR, "reconstructions")
TRAINING_STATE_PATH = os.path.join(CHECKPOINT_DIR, "mae_byol_state.pth")
RESUME_CHECKPOINT = TRAINING_STATE_PATH

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RECON_DIR, exist_ok=True)

IMAGE_SIZE = 224
PATCH_SIZE = 16
MASK_RATIO = 0.75
BATCH_SIZE = 64

ENCODER_MODEL_NAME = "vit_tiny_patch16_224"
DECODER_EMBED_DIM = 192
DECODER_DEPTH = 4
DECODER_NUM_HEADS = 3
PROJECTION_DIM = 256

MAE_LOSS_WEIGHT = 1.0   
BYOL_LOSS_WEIGHT = 0.5   

MOMENTUM_BASE = 0.996

END_EPOCH = 300
LEARNING_RATE = 1.5e-4
WEIGHT_DECAY = 0.05
MIN_LR = 1e-6
SAVE_EVERY = 50

# ================================================================
# 1. REPRODUCIBILITY & DEVICE SETUP
# ================================================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

seed_everything(SEED)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Executing JMBL Pretraining on Device: {device}")
print("=" * 70)

# ================================================================
# 2. ROBUST DATASET & PREPROCESSING
# ================================================================
class PretrainImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        for root, _, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    self.image_paths.append(os.path.join(root, file))
        self.image_paths.sort()
        print(f"Found {len(self.image_paths)} pretraining images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        max_retries = 5
        for attempt in range(max_retries):
            img_path = self.image_paths[idx]
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    if self.transform is not None:
                        view1 = self.transform(img)
                        view2 = self.transform(img)
                        return view1, view2
            except Exception as e:
                print(f"Error loading image {img_path} (Attempt {attempt+1}/{max_retries}): {e}")
                idx = (idx + 1) % len(self.image_paths)
        raise RuntimeError(f"Failed to load valid image after {max_retries} consecutive attempts.")

pretrain_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.2, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ================================================================
# 3. ARCHITECTURE: JMBL (MAE + BYOL)
# ================================================================
class MAE_Symmetric_BYOL(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        mask_ratio=0.75,
        encoder_name="vit_tiny_patch16_224",
        decoder_embed_dim=192,
        decoder_depth=4,
        decoder_num_heads=3,
        proj_dim=256
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.mask_ratio = mask_ratio

        # Online Network (f_theta, h_psi, q_omega)
        self.encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)
        self.embed_dim = self.encoder.embed_dim
        self.num_patches = self.encoder.patch_embed.num_patches

        self.online_projector = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, proj_dim)
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

        # Target Network (f_xi, h_zeta; EMA updated)
        self.target_encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)
        self.target_projector = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, proj_dim)
        )
        self.init_target_network()

        # MAE Decoder (g_phi)
        self.decoder_embed = nn.Linear(self.embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim))

        self.decoder_blocks = nn.ModuleList([
            Block(dim=decoder_embed_dim, num_heads=decoder_num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=nn.LayerNorm)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_chans)

        self.initialize_weights()

    def train(self, mode=True):
        """Keep target network locked in eval mode."""
        super().train(mode)
        self.target_encoder.eval()
        self.target_projector.eval()
        return self

    def init_target_network(self):
        for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        self.target_encoder.eval()
        self.target_projector.eval()

    @torch.no_grad()
    def update_target_network(self, m):
        for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(m).add_(param_q.data, alpha=1.0 - m)
        for param_q, param_k in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            param_k.data.mul_(m).add_(param_q.data, alpha=1.0 - m)
        self.target_encoder.eval()
        self.target_projector.eval()

    def initialize_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.decoder_pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.decoder_embed.weight)
        nn.init.constant_(self.decoder_embed.bias, 0)
        nn.init.xavier_uniform_(self.decoder_pred.weight)
        nn.init.constant_(self.decoder_pred.bias, 0)

    def patchify(self, imgs):
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], self.in_chans, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p * p * self.in_chans)

    def unpatchify(self, x):
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], h, w, p, p, self.in_chans)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], self.in_chans, h * p, w * p)

    def random_masking(self, x):
        """Sample masks M in {0, 1}^{B x N} at ratio rho and extract visible tokens."""
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, 1, ids_restore)

        return x_visible, mask, ids_restore, ids_keep

    def forward_encoder(self, imgs):
        x = self.encoder.patch_embed(imgs)
        B, N, D = x.shape

        x_visible, mask, ids_restore, ids_keep = self.random_masking(x)

        pos_embed = self.encoder.pos_embed[:, 1:, :]
        pos_keep = torch.gather(pos_embed.expand(B, -1, -1), 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        x_visible = x_visible + pos_keep

        cls_token = self.encoder.cls_token + self.encoder.pos_embed[:, :1, :]
        x_encoded = torch.cat([cls_token.expand(B, -1, -1), x_visible], dim=1)

        for block in self.encoder.blocks:
            x_encoded = block(x_encoded)

        return self.encoder.norm(x_encoded), mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        cls_token = x[:, :1, :]
        x_visible = x[:, 1:, :]

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_full = torch.cat([x_visible, mask_tokens], dim=1)
        x_full = torch.gather(x_full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]))

        x = torch.cat([cls_token, x_full], dim=1) + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x = block(x)

        return self.decoder_pred(self.decoder_norm(x)[:, 1:, :])

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / torch.sqrt(var + 1e-6)

        loss_per_patch = (pred - target).pow(2).mean(dim=-1)
        return (loss_per_patch * mask).sum() / (mask.sum() + 1e-6)

    def byol_loss_fn(self, p, z):
        p = F.normalize(p, dim=-1, p=2)
        z = F.normalize(z, dim=-1, p=2)
        return 2 - 2 * (p * z).sum(dim=-1).mean()

    def forward(self, view1, view2, alpha=1.0, beta=0.5):
        total_loss = view1.new_zeros(())
        mae_loss = view1.new_zeros(())
        byol_loss = view1.new_zeros(())
        pred = None
        mask = None

        # MAE branch (active if alpha > 0)
        if alpha > 0:
            h_vis, mask, ids_restore = self.forward_encoder(view1)
            pred = self.forward_decoder(h_vis, ids_restore)
            mae_loss = self.forward_loss(view1, pred, mask)
            total_loss = total_loss + alpha * mae_loss

        # Symmetric BYOL branch (active if beta > 0)
        if beta > 0:
            feat1 = self.encoder(view1)
            feat2 = self.encoder(view2)

            p1 = self.predictor(self.online_projector(feat1))
            p2 = self.predictor(self.online_projector(feat2))

            with torch.no_grad():
                target_feat1 = self.target_encoder(view1)
                target_feat2 = self.target_encoder(view2)
                z1 = self.target_projector(target_feat1)
                z2 = self.target_projector(target_feat2)

            byol_loss = (self.byol_loss_fn(p1, z2) + self.byol_loss_fn(p2, z1)) / 2.0
            total_loss = total_loss + beta * byol_loss

        return total_loss, mae_loss, byol_loss, pred, mask

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def train_mae_byol():
    if MAE_LOSS_WEIGHT < 0 or BYOL_LOSS_WEIGHT < 0:
        raise ValueError("MAE_LOSS_WEIGHT (alpha) and BYOL_LOSS_WEIGHT (beta) must be >= 0.")

    print("Initializing Model...")
    model = MAE_Symmetric_BYOL(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        mask_ratio=MASK_RATIO,
        encoder_name=ENCODER_MODEL_NAME,
        decoder_embed_dim=DECODER_EMBED_DIM,
        decoder_depth=DECODER_DEPTH,
        decoder_num_heads=DECODER_NUM_HEADS,
        proj_dim=PROJECTION_DIM
    ).to(device)

    dataset = PretrainImageDataset(PRETRAIN_DIR, transform=pretrain_transform)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found in {PRETRAIN_DIR}. Please set a valid PRETRAIN_DIR.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=4 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda")
    )

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=END_EPOCH, eta_min=MIN_LR)

    start_epoch = 1
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        print(f"Resuming from checkpoint: {RESUME_CHECKPOINT}")
        checkpoint = torch.load(RESUME_CHECKPOINT, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1

    print(f"\nStarting Pre-Training from epoch {start_epoch} to {END_EPOCH}...\n")

    for epoch in range(start_epoch, END_EPOCH + 1):
        model.train()
        running_total, running_mae, running_byol = 0.0, 0.0, 0.0
        samples_seen = 0

        current_m = 1.0 - (1.0 - MOMENTUM_BASE) * (math.cos(math.pi * epoch / END_EPOCH) + 1) / 2

        progress = tqdm(loader, desc=f"Epoch {epoch}/{END_EPOCH}")
        for view1, view2 in progress:
            view1, view2 = view1.to(device, non_blocking=True), view2.to(device, non_blocking=True)
            B = view1.shape[0]

            optimizer.zero_grad(set_to_none=True)
            total_loss, mae_loss, byol_loss, _, _ = model(
                view1, view2, alpha=MAE_LOSS_WEIGHT, beta=BYOL_LOSS_WEIGHT
            )

            # Single backward pass over active parameters (unused branch parameters have grad=None)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # EMA update for target encoder and projector when beta > 0
            if BYOL_LOSS_WEIGHT > 0:
                model.update_target_network(current_m)

            running_total += total_loss.item() * B
            running_mae += mae_loss.item() * B
            running_byol += byol_loss.item() * B
            samples_seen += B

            progress.set_postfix({
                "Total": f"{total_loss.item():.4f}",
                "MAE": f"{mae_loss.item():.4f}",
                "BYOL": f"{byol_loss.item():.4f}"
            })

        scheduler.step()

        avg_total = running_total / samples_seen
        avg_mae = running_mae / samples_seen
        avg_byol = running_byol / samples_seen
        print(f"Epoch [{epoch}/{END_EPOCH}] Total: {avg_total:.4f} | MAE: {avg_mae:.4f} | BYOL: {avg_byol:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # ==========================================================
        # SAVE STATE AFTER EVERY EPOCH
        # ==========================================================
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "momentum": current_m,
        }

        torch.save(state, TRAINING_STATE_PATH)

        if epoch % SAVE_EVERY == 0 or epoch == END_EPOCH:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"mae_byol_epoch_{epoch:03d}.pth")
            torch.save(state, ckpt_path)
            print(f"  → Saved periodic checkpoint snapshot: {ckpt_path}")

        if (epoch % 10 == 0 or epoch == END_EPOCH) and MAE_LOSS_WEIGHT > 0:
            model.eval()
            with torch.no_grad():
                try:
                    v1, _ = next(iter(loader))
                    v1 = v1[:8].to(device)
                    _, _, _, pred, _ = model(v1, v1, alpha=1.0, beta=0.0)

                    target = model.patchify(v1)
                    mean = target.mean(dim=-1, keepdim=True)
                    var = target.var(dim=-1, keepdim=True)
                    pred_denorm = pred * torch.sqrt(var + 1e-6) + mean

                    recon = model.unpatchify(pred_denorm)
                    mean_rgb = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
                    std_rgb = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

                    recon = recon * std_rgb + mean_rgb
                    recon = torch.clamp(recon, 0, 1)

                    orig = v1 * std_rgb + mean_rgb
                    orig = torch.clamp(orig, 0, 1)

                    grid = torch.cat([orig, recon], dim=0)
                    save_image(grid, os.path.join(RECON_DIR, f"recon_epoch_{epoch:03d}.png"), nrow=8)
                    print(f"  → Saved reconstructions to {RECON_DIR}")
                except Exception as e:
                    print(f"  → Could not save reconstructions: {e}")
            model.train()

if __name__ == "__main__":
    train_mae_byol()
