import torch
import torch.nn as nn
import argparse
import os
import sys
from datetime import datetime
from utils.utils import Averager, calc_psnr
from models.EfficientViM import EfficientViM_SR, EfficientViM_CUSTOM
from models.SRNO import SRNO
from models.EDSR import make_edsr_baseline
from data.wrappers import SRImplicitDownsampledFast
from data.image_folder import ImageFolder
from torch.utils.data import DataLoader
from test import super_resolve_image_batch
from tqdm import tqdm


class Logger:
    """Custom logger that writes to both console and file"""
    def __init__(self, log_path):
        self.log_path = log_path
        self.terminal = sys.stdout
        
    def write(self, message):
        self.terminal.write(message)
        with open(self.log_path, 'a') as f:
            f.write(message)
    
    def flush(self):
        self.terminal.flush()


def parse_args():
    parser = argparse.ArgumentParser(description='Super Resolution Training with SRNO')
    
    # Training configuration
    parser.add_argument('--gpu', type=int, default=2, help='GPU index to use for training')
    parser.add_argument('--sample_gpu', type=int, default=None, help='GPU index to use for validation/sampling (if None, use same as --gpu)')
    parser.add_argument('--epoch', type=int, default=10000, help='Number of training epochs')
    parser.add_argument('--warmup_epoch', type=int, default=100, help='Number of warmup epochs')
    parser.add_argument('--log_interval', type=int, default=50, help='Log interval in epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--inp_size', type=int, default=64, help='Input patch size')
    
    # Model configuration
    parser.add_argument('--model', type=str, default='efficientvim', 
                       choices=['efficientvim', 'edsr'],
                       help='Model architecture to use')
    parser.add_argument('--embed_dim', type=int, nargs=3, default=[128, 192, 320],
                       help='Embedding dimensions for EfficientViM (3 values)')
    parser.add_argument('--depths', type=int, nargs=3, default=[2, 2, 2],
                       help='Depths for EfficientViM (3 values)')
    parser.add_argument('--mlp_ratio', type=float, default=4.0,
                       help='MLP ratio for EfficientViM')
    parser.add_argument('--ssd_expand', type=float, default=1.0,
                       help='SSD expansion for EfficientViM')
    parser.add_argument('--state_dim', type=int, nargs=3, default=[49, 25, 9],
                       help='State dimensions for EfficientViM (3 values)')
    parser.add_argument('--freeze_SRNO', action='store_true', default=True, help='Freeze SRNO parameters except encoder')
    parser.add_argument('--no_freeze_SRNO', dest='freeze_SRNO', action='store_false', help='Do not freeze SRNO parameters except encoder')
    
    
    # Optimizer configuration
    parser.add_argument('--base_lr', type=float, default=1e-3, help='Base learning rate')
    parser.add_argument('--min_lr', type=float, default=2e-5, help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    
    # EMA configuration
    parser.add_argument('--use_ema', action='store_true', default=True, help='Use EMA')
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', help='Do not use EMA')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='EMA decay rate')
    
    # Paths
    parser.add_argument('--path', type=str, default='./results', 
                       help='Path to save models and generated samples')
    parser.add_argument('--train_data', type=str, default='./DIV2k/DIV2K_train_HR',
                       help='Path to training data')
    parser.add_argument('--valid_data', type=str, default='./DIV2k/DIV2K_valid_HR',
                       help='Path to validation data')
    parser.add_argument('--pretrain', type=str, default=None,
                       help='Path to pretrained model')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    return parser.parse_args()


def create_model(args):
    """Create model based on arguments"""
    if args.model == 'efficientvim':
        encoder = EfficientViM_CUSTOM(
            embed_dim=args.embed_dim,
            depths=args.depths,
            mlp_ratio=args.mlp_ratio,
            ssd_expand=args.ssd_expand,
            state_dim=args.state_dim
        )
    elif args.model == 'edsr':
        encoder = make_edsr_baseline()
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return SRNO(encoder=encoder)


def log_model_info(args, model, logger_file):
    """Log model configuration and parameters"""
    with open(logger_file, 'a') as f:
        f.write("=" * 80 + "\n")
        f.write(f"Training Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Model Configuration:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Architecture: {args.model.upper()}\n")
        
        if args.model == 'efficientvim':
            f.write(f"  Embedding Dimensions: {args.embed_dim}\n")
            f.write(f"  Depths: {args.depths}\n")
            f.write(f"  MLP Ratio: {args.mlp_ratio}\n")
            f.write(f"  SSD Expand: {args.ssd_expand}\n")
            f.write(f"  State Dimensions: {args.state_dim}\n")
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        f.write(f"  Total Parameters: {total_params:,}\n")
        f.write(f"  Trainable Parameters: {trainable_params:,}\n")
        f.write("\n")


def log_training_config(args, optimizer, logger_file):
    """Log training configuration"""
    with open(logger_file, 'a') as f:
        f.write("Training Configuration:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Training Device: cuda:{args.gpu}\n")
        f.write(f"  Sampling Device: cuda:{args.sample_gpu if args.sample_gpu is not None else args.gpu}\n")
        f.write(f"  Epochs: {args.epoch}\n")
        f.write(f"  Warmup Epochs: {args.warmup_epoch}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
        f.write(f"  Input Patch Size: {args.inp_size}\n")
        f.write(f"  Log Interval: {args.log_interval} epochs\n")
        f.write("\n")
        
        f.write("Optimizer Configuration:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Optimizer: {optimizer.__class__.__name__}\n")
        f.write(f"  Base Learning Rate: {args.base_lr:.2e}\n")
        f.write(f"  Min Learning Rate: {args.min_lr:.2e}\n")
        f.write(f"  Weight Decay: {args.weight_decay:.2e}\n")
        f.write(f"  Betas: (0.9, 0.999)\n")
        f.write("\n")
        
        f.write("EMA Configuration:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Use EMA: {args.use_ema}\n")
        if args.use_ema:
            f.write(f"  EMA Decay: {args.ema_decay}\n")
            f.write(f"  EMA Start: After warmup ({args.warmup_epoch} epochs)\n")
        f.write("\n")
        f.write("=" * 80 + "\n\n")


def log_iteration(iteration, train_loss, current_lr, total_grad_norm, 
                 rec_mean, rec_std, rec_abs_mean, rec_max, rec_min,
                 avg_alpha, min_alpha, max_alpha, pred_mean, logger_file):
    """Log iteration metrics"""
    log_msg = f"\nIteration {iteration}:\n"
    log_msg += f"  Loss: {train_loss:.6f}\n"
    log_msg += f"  Learning Rate: {current_lr:.2e}\n"
    log_msg += f"  Gradient Norm: {total_grad_norm:.6f}\n"
    log_msg += f"  REC - Mean: {rec_mean:.6f}, Std: {rec_std:.6f}, AbsMean: {rec_abs_mean:.6f}\n"
    log_msg += f"  REC - Max: {rec_max:.6f}, Min: {rec_min:.6f}\n"
    log_msg += f"  Alpha - Avg: {avg_alpha:.6f}, Min: {min_alpha:.6f}, Max: {max_alpha:.6f}\n"
    log_msg += f"  Pred Mean: {pred_mean:.6f}\n"
    
    print(log_msg)
    with open(logger_file, 'a') as f:
        f.write(log_msg)


def update_ema(ema_model, model, decay=0.9999):
    """Update EMA model parameters"""
    with torch.no_grad():
        for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
            if model_param.requires_grad:
                ema_param.data.mul_(decay).add_(model_param.data, alpha=1 - decay)


def save_checkpoint(checkpoint_path, epoch, iteration, model, ema_model, optimizer, scheduler, args, loss=None):
    """Save complete training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'args': vars(args),  # Save all training arguments
    }
    
    # Save loss if provided
    if loss is not None:
        checkpoint['loss'] = loss
    
    # Save EMA model if it exists
    if ema_model is not None:
        checkpoint['ema_model_state_dict'] = ema_model.state_dict()
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")



def load_checkpoint(checkpoint_path, model, ema_model, optimizer, scheduler, device):
    """Load complete training checkpoint"""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load EMA model state if available
    if ema_model is not None and 'ema_model_state_dict' in checkpoint:
        ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        print("EMA model state loaded")
    
    # Load optimizer state
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint['epoch']
    iteration = checkpoint['iteration']
    
    print(f"Resumed from epoch {epoch}, iteration {iteration}")
    
    return epoch, iteration


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.path, exist_ok=True)
    
    # Setup logger
    log_file = os.path.join(args.path, f'log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    # Device setup
    DEVICE = f"cuda:{args.gpu}"
    SAMPLE_DEVICE = f"cuda:{args.sample_gpu}" if args.sample_gpu is not None else "cpu"
    
    # Create model
    print("Creating model...")
    srno = create_model(args)
    srno.to(DEVICE)
    
    # Freeze non-encoder parameters
    if args.pretrain!= None:
        if args.freeze_SRNO:
            srno.load(args.pretrain, False)
            for name, param in srno.named_parameters():
                if not name.startswith("encoder."):
                    param.requires_grad = False
        else:
            srno.load(args.pretrain, True)
    else:
        if args.freeze_SRNO:
            for name, param in srno.named_parameters():
                if not name.startswith("encoder."):
                    param.requires_grad = False
    
    # Log model info
    log_model_info(args, srno, log_file)
    print(f"Total trainable parameters: {sum(p.numel() for p in srno.parameters() if p.requires_grad):,}")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, srno.parameters()), 
        lr=args.base_lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )
    
    # Log training configuration
    log_training_config(args, optimizer, log_file)
    
    # Setup learning rate scheduler
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = ImageFolder(args.train_data)
    train_dataset = SRImplicitDownsampledFast(
        train_dataset, 
        inp_size=args.inp_size, 
        scale_min=1, 
        scale_max=4, 
        augment=False
    )
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True,
        persistent_workers=True
    )
    valid_dataset = ImageFolder(args.valid_data)
    
    total_steps = args.epoch * len(train_loader)
    warmup_steps = args.warmup_epoch * len(train_loader)
    
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=0.1, 
        total_iters=warmup_steps
    )
    
    main_scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=total_steps - warmup_steps,
        eta_min=args.min_lr
    )
    
    scheduler = SequentialLR(
        optimizer, 
        schedulers=[warmup_scheduler, main_scheduler], 
        milestones=[warmup_steps]
    )
    
    # Setup EMA
    ema_srno = None
    
    # Setup loss
    loss_fn = nn.L1Loss()
    train_loss = Averager()
    
    # Resume from checkpoint if specified
    start_epoch = 0
    start_iteration = 0
    best_loss = float('inf')
    
    if args.resume:
        if os.path.exists(args.resume):
            # Load EMA model first if it was being used
            if args.use_ema:
                ema_srno = create_model(args)
                ema_srno.to(DEVICE)
                ema_srno.eval()
                for param in ema_srno.parameters():
                    param.requires_grad_(False)
            
            # Load checkpoint
            start_epoch, start_iteration = load_checkpoint(
                args.resume, srno, ema_srno, optimizer, scheduler, DEVICE
            )
            
            # Load best loss if available
            checkpoint = torch.load(args.resume, map_location=DEVICE)
            if 'loss' in checkpoint:
                best_loss = checkpoint['loss']
                print(f"Resuming with best loss: {best_loss:.6f}")
            
            print(f"Resuming training from epoch {start_epoch}, iteration {start_iteration}")
        else:
            print(f"Warning: Resume checkpoint {args.resume} not found. Starting from scratch.")
    
    # Data normalization
    data_norm = {
        "inp": {"sub": [0.5], "div": [0.5]},
        "gt": {"sub": [0.5], "div": [0.5]}
    }
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).to(DEVICE)
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).to(DEVICE)
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).to(DEVICE)
    gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).to(DEVICE)
    
    # Training loop
    iteration = start_iteration
    log_interval_iters = args.log_interval * len(train_loader)
    
    print("Starting training...")
    for epoch in range(start_epoch, args.epoch):
        pbar = tqdm(train_loader, leave=False, desc=f'Epoch {epoch + 1}/{args.epoch}')
        for batch in pbar:
            # Move batch to device
            for k, v in batch.items():
                batch[k] = v.to(DEVICE, non_blocking=True)
            
            # Forward pass
            inp = (batch['inp'] - inp_sub) / inp_div
            rec, pred = srno(inp, batch['coord'].to(DEVICE), batch['cell'].to(DEVICE))
            gt = (batch['gt'] - gt_sub) / gt_div
            
            # Compute loss
            loss = loss_fn(pred, gt)
            train_loss.add(loss.item())
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(srno.parameters(), max_norm=5.0)
            
            # Optimizer step
            optimizer.step()
            scheduler.step()
            
            # Update EMA (only after warmup)
            if args.use_ema and iteration >= warmup_steps:
                if ema_srno is None:
                    # Create EMA model by loading state dict instead of deepcopy
                    ema_srno = create_model(args)
                    ema_srno.load_state_dict(srno.state_dict())
                    ema_srno.to(DEVICE)
                    ema_srno.eval()
                    for param in ema_srno.parameters():
                        param.requires_grad_(False)
                update_ema(ema_srno, srno, args.ema_decay)
            
            # Update progress bar
            pbar.set_description(
                f'Epoch {epoch + 1}/{args.epoch} - loss: {train_loss.item():.4f} - '
                f'psnr {calc_psnr(pred, gt):.2f}'
            )
            
            # Logging and validation
            if iteration % log_interval_iters == 0:
                current_loss = train_loss.item()
                
                # Save latest checkpoint (always)
                save_checkpoint(
                    os.path.join(args.path, "checkpoint_latest.pth"),
                    epoch, iteration, srno, ema_srno, optimizer, scheduler, args, loss=current_loss
                )
                
                # Save best checkpoint (only if loss improved)
                if current_loss < best_loss:
                    best_loss = current_loss
                    save_checkpoint(
                        os.path.join(args.path, "checkpoint_best.pth"),
                        epoch, iteration, srno, ema_srno, optimizer, scheduler, args, loss=best_loss
                    )
                    print(f"New best loss: {best_loss:.6f}")
                
                # Save models (for inference compatibility)
                srno.save(os.path.join(args.path, "srno_encoded.pth"))
                if args.use_ema and ema_srno is not None:
                    ema_srno.save(os.path.join(args.path, "srno_encoded_ema.pth"))
                
                eval_model = srno
                
                # Move model to sample device for validation
                if SAMPLE_DEVICE != DEVICE:
                    eval_model = eval_model.to(SAMPLE_DEVICE)
                
                eval_model.eval()
                
                print("Start validation...")
                with torch.no_grad():
                    import torchvision.transforms as transforms
                    import torch.nn.functional as F
                    from PIL import Image
                    import random
                    
                    sample_indices = random.sample(range(len(valid_dataset)), 5)
                    scales = [6, 12]

                    for scale in scales:
                        psnr_sum = 0
                        num = 0
                        for i, idx in enumerate(sample_indices):    
                            hr = valid_dataset[idx].unsqueeze(0)
                            lr = F.interpolate(hr, scale_factor=1/scale, mode='bicubic', align_corners=False)
                            # Clamp LR to [0, 1] range because bicubic interpolation can produce values outside this range
                            lr = torch.clamp(lr, 0, 1)
                            
                            # Super resolve on sample device
                            rec, ret = super_resolve_image_batch(
                                eval_model, lr.to(SAMPLE_DEVICE), scale, SAMPLE_DEVICE, 
                            )
                            
                            rec.unsqueeze_(0)
                            ret.unsqueeze_(0)
                            if rec.shape == hr.shape:
                                psnr_sum += calc_psnr(ret.to(SAMPLE_DEVICE), hr.to(SAMPLE_DEVICE))
                                num+=1
                                
                            
                            # Save comparison images
                            lr_pil = transforms.ToPILImage()(lr.cpu().squeeze(0))
                            hr_pil = transforms.ToPILImage()(hr.cpu().squeeze(0))
                            rec_pil = transforms.ToPILImage()(rec.cpu().squeeze(0))
                            ret_pil = transforms.ToPILImage()(ret.cpu().squeeze(0))
                            
                            images = [lr_pil, rec_pil, ret_pil, hr_pil]
                            widths = [img.size[0] for img in images]
                            heights = [img.size[1] for img in images]
                            total_width = sum(widths)
                            max_height = max(heights)
                            
                            combined = Image.new('RGB', (total_width, max_height))
                            x_offset = 0
                            for img in images:
                                combined.paste(img, (x_offset, 0))
                                x_offset += img.size[0]
                            
                            combined.save(os.path.join(args.path, f'{i}_scale{scale}x.png'))
                        if num > 0:
                            print(f"Scale {scale}x - PSNR_AVG: {psnr_sum/num:.2f}")
                            with open(log_file, 'a') as f:
                                f.write(f"Scale {scale}x - PSNR_AVG: {psnr_sum/num:.2f}\n")
                    # Compute metrics
                    rec_mean = rec.mean().item()
                    rec_std = rec.std().item()
                    rec_max = rec.max().item()
                    rec_min = rec.min().item()
                    rec_abs_mean = rec.abs().mean().item()
                    
                    total_grad_norm = 0
                    for p in srno.parameters():
                        if p.grad is not None:
                            total_grad_norm += p.grad.data.norm(2).item() ** 2
                    total_grad_norm = total_grad_norm ** 0.5
                    
                    alpha_values = []
                    for name, param in srno.named_parameters():
                        if 'alpha' in name:
                            alpha_values.append(param.mean().item())
                    avg_alpha = sum(alpha_values) / len(alpha_values) if alpha_values else 0
                    min_alpha = min([p.min().item() for n, p in srno.named_parameters() if 'alpha' in n]) if alpha_values else 0
                    max_alpha = max([p.max().item() for n, p in srno.named_parameters() if 'alpha' in n]) if alpha_values else 0
                    
                    current_lr = optimizer.param_groups[0]['lr']
                    
                    # Log metrics
                    log_iteration(
                        iteration, train_loss.item(), current_lr, total_grad_norm,
                        rec_mean, rec_std, rec_abs_mean, rec_max, rec_min,
                        avg_alpha, min_alpha, max_alpha, pred.mean().item(),
                        log_file
                    )
                
                # Move model back to training device
                if SAMPLE_DEVICE != DEVICE:
                    eval_model = eval_model.to(DEVICE)
                    if args.use_ema and ema_srno is not None:
                        ema_srno = eval_model
                
                srno.train()
            
            # Clean up
            pred = None
            loss = None
            iteration += 1
    
    # Save final checkpoint as latest
    final_loss = train_loss.item()
    save_checkpoint(
        os.path.join(args.path, "checkpoint_latest.pth"),
        args.epoch - 1, iteration, srno, ema_srno, optimizer, scheduler, args, loss=final_loss
    )
    
    # Update best checkpoint if final loss is better
    if final_loss < best_loss:
        save_checkpoint(
            os.path.join(args.path, "checkpoint_best.pth"),
            args.epoch - 1, iteration, srno, ema_srno, optimizer, scheduler, args, loss=final_loss
        )
        print(f"Final model achieved new best loss: {final_loss:.6f}")
    
    print("Training completed!")
    with open(log_file, 'a') as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"Training Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Best Loss: {best_loss:.6f}\n")
        f.write("=" * 80 + "\n")


if __name__ == '__main__':
    main()
