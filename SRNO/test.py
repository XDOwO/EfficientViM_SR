import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import os
import argparse
from torchvision import transforms

from models.EfficientViM import EfficientViM_CUSTOM
from models.EDSR import make_edsr_baseline
from models.SRNO import SRNO
from utils.utils import make_coord

def load_image(image_path, device):
    """Load and preprocess image"""
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor

def normalize_tensor(tensor):
    """Normalize tensor to [-1, 1] range"""
    return (tensor - 0.5) / 0.5

def denormalize_tensor(tensor):
    """Denormalize tensor from [-1, 1] to [0, 1] range"""
    return tensor * 0.5 + 0.5

def tensor_to_image(tensor, already_normalized=False):
    """Convert tensor to PIL Image"""
    if not already_normalized:
        tensor = denormalize_tensor(tensor)
    tensor = torch.clamp(tensor, 0, 1)
    array = tensor.cpu().squeeze(0).permute(1, 2, 0).numpy()
    array = (array * 255).astype(np.uint8)
    return Image.fromarray(array)

def super_resolve_image_direct(model, lr_image, scale_factor=4, device='cuda:0', save_components=False, save_prefix="output"):
    """Perform super resolution on the entire image directly"""
    model.eval()
    
    with torch.no_grad():
        # Normalize input to [-1, 1] range
        lr_image = normalize_tensor(lr_image)
        
        # Get input dimensions
        B, C, H, W = lr_image.shape
        # print(f"Direct processing: {H}x{W} input")
        
        # Calculate target output size
        target_h = H * scale_factor
        target_w = W * scale_factor
        
        # Create coordinates for the entire output
        coord = make_coord((target_h, target_w), flatten=False).to(device)
        coord = coord.unsqueeze(0)
        
        # Create cell (pixel size in coordinate space)
        cell = torch.ones(1, 2).to(device)
        cell[..., 0] = 2 / target_h
        cell[..., 1] = 2 / target_w
        
        # Process entire image
        rec, ret = model(lr_image, coord, cell)
        
        # Convert back to [0,1] range
        rec = (rec * 0.5 + 0.5).clamp(0, 1)
        ret = (ret * 0.5 + 0.5).clamp(0, 1)
        
        if save_components:
            # Save rec (model residual output) and ret (final result)
            rec_pil = tensor_to_image(rec, already_normalized=True)
            ret_pil = tensor_to_image(ret, already_normalized=True)
            rec_pil.save(f"{save_prefix}_rec.png")
            ret_pil.save(f"{save_prefix}_ret.png")
            print(f"Saved rec to {save_prefix}_rec.png")
            print(f"Saved ret to {save_prefix}_ret.png")
        
        return ret

def super_resolve_image_sliding(model, lr_image, scale_factor=4, device='cuda:0', patch_size=64, overlap=16, return_rec=False):
    """Perform super resolution using sliding window approach"""
    model.eval()
    
    with torch.no_grad():
        # Normalize input to [-1, 1] range
        lr_image = normalize_tensor(lr_image)
        
        # Remove batch dimension and work with single image
        img_input = lr_image.squeeze(0)  # [C, H, W]
        C, H, W = img_input.shape
        original_h, original_w = H, W  # Store original dimensions
        print(f"Original input shape: {img_input.shape}, range: [{img_input.min():.3f}, {img_input.max():.3f}]")
        
        # Calculate target output size based on original input
        target_h = original_h * scale_factor
        target_w = original_w * scale_factor
        
        # If input is too small, enlarge to minimum patch_size for processing
        enlarge_factor = 1.0
        if H < patch_size or W < patch_size:
            enlarge_factor = patch_size / min(H, W)
            new_h = max(int(H * enlarge_factor), patch_size)
            new_w = max(int(W * enlarge_factor), patch_size)
            print(f"Enlarging from {H}x{W} to {new_h}x{new_w} for processing")
            img_input = F.interpolate(img_input.unsqueeze(0), 
                                    size=(new_h, new_w), 
                                    mode='bilinear', 
                                    align_corners=False).squeeze(0)
            H, W = new_h, new_w
        
        # Process with current scale factor
        h_out = H * scale_factor
        w_out = W * scale_factor
        print(f"Processing {H}x{W} input -> {h_out}x{w_out} intermediate output")
        
        # Initialize output and weight map
        output = torch.zeros(3, h_out, w_out)
        rec_output = torch.zeros(3, h_out, w_out) if return_rec else None
        weight_map = torch.zeros(h_out, w_out)
        
        # Calculate stride
        stride = patch_size - overlap
        
        # Generate patch positions
        y_positions = list(range(0, H - patch_size + 1, stride))
        if y_positions and y_positions[-1] < H - patch_size:
            y_positions.append(H - patch_size)
        elif not y_positions:
            y_positions = [0]
        
        x_positions = list(range(0, W - patch_size + 1, stride))
        if x_positions and x_positions[-1] < W - patch_size:
            x_positions.append(W - patch_size)
        elif not x_positions:
            x_positions = [0]
        
        # Process each patch
        for y in y_positions:
            for x in x_positions:
                # Extract patch
                patch = img_input[:, y:y+patch_size, x:x+patch_size]
                
                # Process patch
                patch_h_out = patch_size * scale_factor
                patch_w_out = patch_size * scale_factor
                coord = make_coord((patch_h_out, patch_w_out), flatten=False).to(device)
                cell = torch.ones(1, 2).to(device)
                cell[:, 0] *= 2 / patch_h_out
                cell[:, 1] *= 2 / patch_w_out
                
                inp = patch.to(device).unsqueeze(0)  # Already normalized
                coord = coord.unsqueeze(0)
                
                # Process patch using model
                patch_rec, patch_pred = model(inp, coord, cell)
                patch_rec = patch_rec.squeeze(0)
                patch_pred = patch_pred.squeeze(0)
                
                # Convert back to [0,1] range and ensure valid values
                patch_rec = (patch_rec * 0.5 + 0.5).clamp(0, 1)
                patch_pred = (patch_pred * 0.5 + 0.5).clamp(0, 1)
                
                # Check for invalid values
                if torch.isnan(patch_pred).any() or torch.isinf(patch_pred).any():
                    print(f"Warning: Invalid values in patch prediction at ({y}, {x})")
                    patch_pred = torch.zeros_like(patch_pred)
                
                if return_rec and (torch.isnan(patch_rec).any() or torch.isinf(patch_rec).any()):
                    print(f"Warning: Invalid values in patch rec at ({y}, {x})")
                    patch_rec = torch.zeros_like(patch_rec)
                
                patch_pred = patch_pred.reshape(3, patch_h_out, patch_w_out).cpu()
                if return_rec:
                    patch_rec = patch_rec.reshape(3, patch_h_out, patch_w_out).cpu()
                
                # Calculate output positions
                y_start = y * scale_factor
                y_end = min(y_start + patch_h_out, h_out)
                x_start = x * scale_factor
                x_end = min(x_start + patch_w_out, w_out)
                
                # Create weight for blending
                actual_h = y_end - y_start
                actual_w = x_end - x_start
                weight = torch.ones(actual_h, actual_w)
                
                # Apply fade for overlapping regions
                if overlap > 0:
                    fade_size = overlap * scale_factor // 2
                    if fade_size > 0:
                        # Fade edges
                        for i in range(min(fade_size, actual_h//2)):
                            alpha = (i + 1) / fade_size
                            weight[i, :] *= alpha  # top
                            weight[-i-1, :] *= alpha  # bottom
                        for i in range(min(fade_size, actual_w//2)):
                            alpha = (i + 1) / fade_size
                            weight[:, i] *= alpha  # left
                            weight[:, -i-1] *= alpha  # right
                
                # Add to output
                pred_crop = patch_pred[:, :actual_h, :actual_w]
                output[:, y_start:y_end, x_start:x_end] += pred_crop * weight
                
                if return_rec:
                    rec_crop = patch_rec[:, :actual_h, :actual_w]
                    rec_output[:, y_start:y_end, x_start:x_end] += rec_crop * weight
                
                weight_map[y_start:y_end, x_start:x_end] += weight
        
        # Normalize by weight map
        weight_map = weight_map.clamp(min=1e-6)
        for c in range(3):
            output[c] = output[c] / weight_map
            if return_rec:
                rec_output[c] = rec_output[c] / weight_map
        
        # Final clamp and validation
        output = output.clamp(0, 1)
        if return_rec:
            rec_output = rec_output.clamp(0, 1)
        
        # Check for invalid values in final output
        if torch.isnan(output).any() or torch.isinf(output).any():
            print(f"Warning: Invalid values in final output, using zeros")
            output = torch.zeros_like(output)
        
        if return_rec and (torch.isnan(rec_output).any() or torch.isinf(rec_output).any()):
            print(f"Warning: Invalid values in final rec output, using zeros")
            rec_output = torch.zeros_like(rec_output)
        
        # Resize to target dimensions if necessary (to maintain exact scale factor from original)
        if output.shape[1] != target_h or output.shape[2] != target_w:
            print(f"Resizing output from {output.shape[1]}x{output.shape[2]} to target {target_h}x{target_w}")
            output = F.interpolate(output.unsqueeze(0), 
                                 size=(target_h, target_w), 
                                 mode='bilinear', 
                                 align_corners=False).squeeze(0)
            if return_rec:
                rec_output = F.interpolate(rec_output.unsqueeze(0), 
                                         size=(target_h, target_w), 
                                         mode='bilinear', 
                                         align_corners=False).squeeze(0)
        
        if return_rec:
            return rec_output.unsqueeze(0), output.unsqueeze(0)  # Return both rec and ret
        else:
            return output.unsqueeze(0)  # Add batch dimension back

def super_resolve_image_batch(model, inp, scale, device, bsize = None):
    def batched_predict(model, inp, coord, cell, bsize):
        with torch.no_grad():
            model.gen_feat(inp)
            n = coord.shape[1]
            ql = 0
            preds = []
            feats = []
            while ql < n:
                qr = min(ql + bsize, n)
                feat,pred = model.query_rgb(coord[:, ql: qr, :], cell)
                ql = qr
                preds.append(pred)
                feats.append(feat)
            pred = torch.cat(preds, dim=2)
            feat = torch.cat(feats, dim=2)
        return feat, pred
    if isinstance(inp, str):
        img = transforms.ToTensor()(Image.open(inp).convert('RGB'))
    else:
        img = inp.squeeze(0)
    h = int(img.shape[-2] * int(scale))
    w = int(img.shape[-1] * int(scale))
    scale = h / img.shape[-2]
    coord = make_coord((h, w), flatten=False).to(device)
    cell = torch.ones(1,2).to(device)
    cell[:, 0] *= 2 / h
    cell[:, 1] *= 2 / w
    
    cell_factor = max(scale/4, 1)
    # Dynamically adjust batch size based on scale to manage memory usage
    if bsize is None:
        bsize = max(50, 300 // max(1, int(scale) // 4))  # Smaller batches for higher scales
    else:
        bsize = bsize
    feat, pred = batched_predict(model, ((img - 0.5) / 0.5).to(device).unsqueeze(0),
        coord.unsqueeze(0), cell_factor*cell, bsize=bsize)
    feat = (feat.squeeze(0) * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    pred = (pred.squeeze(0) * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    return feat, pred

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

def main():
    parser = argparse.ArgumentParser(description='Super Resolution Test')
    parser.add_argument('--input', '-i', type=str, required=True, 
                       help='Input image path')
    parser.add_argument('--output', '-o', type=str, default='sr_evm.png',
                       help='Output image path')
    parser.add_argument('--path', '-m', type=str, default='./results/srno_encoded.pth',
                       help='model path')
    parser.add_argument('--scale', '-s', type=int, default=4,
                       help='Super resolution scale factor')
    parser.add_argument('--gpu', type=int, default=4,
                       help='GPU index to use')
    parser.add_argument('--sliding-window', action='store_true',
                       help='Use sliding window processing (for large images or limited memory)')
    parser.add_argument('--batch', action='store_true',
                       help='Use batch processing (the code from the source)')
    parser.add_argument('--patch-size', type=int, default=256,
                       help='Patch size for sliding window (default: 256)')
    parser.add_argument('--overlap', type=int, default=32,
                       help='Overlap size for sliding window (default: 32)')
    parser.add_argument('--save-components', action='store_true',
                       help='Save rec and ret components separately')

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
    
    args = parser.parse_args()
    
    # Set device
    # device = "cpu" #f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    # print(f"Using device: {device}")
    
    # Load model
    # print("Loading model...")
    ema_srno = create_model(args)
    
    try:
        # Load model weights from specified path
        ema_srno.load(args.path, load_encoder=True)
        # print(f"Successfully loaded model from {args.path}")
    except FileNotFoundError:
        print(f"Error: Model file {args.path} not found.")
        print("Please check the path and ensure the model weights exist.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    ema_srno.to(device)
    ema_srno.eval()
    
    # Load and process input image
    # print(f"Loading input image: {args.input}")
    if not os.path.exists(args.input):
        print(f"Input image {args.input} does not exist.")
        return
    
    lr_image = load_image(args.input, device)
    
    import time
    start_time = time.time()
    if args.sliding_window:
        # print("Using sliding window processing...")
        sr_image = super_resolve_image_sliding(ema_srno, lr_image, args.scale, device, 
                                             patch_size=args.patch_size, overlap=args.overlap)
    elif args.batch:
        _, sr_image = super_resolve_image_batch(ema_srno, args.input, args.scale, device)
    else:
        # print("Using direct processing...")
        output_prefix = args.output.rsplit('.', 1)[0] if '.' in args.output else args.output
        sr_image = super_resolve_image_direct(ema_srno, lr_image, args.scale, device, 
                                            save_components=args.save_components, 
                                            save_prefix=output_prefix)
    end_time = time.time()
    print(f"Inference Time: {end_time - start_time:.2f} seconds.")
    
    # Convert to PIL Image and save
    sr_pil = tensor_to_image(sr_image, already_normalized=True)  # SR output is already [0,1]
    sr_pil.save(args.output)
    # print(f"Super-resolved image saved to: {args.output}")
    
    # Print image info  
    lr_pil = tensor_to_image(lr_image, already_normalized=False)  # LR needs denormalization
    # print(f"Input size: {lr_pil.size}")
    # print(f"Output size: {sr_pil.size}")
    # print(f"Scale factor: {sr_pil.size[0] // lr_pil.size[0]}x")

if __name__ == "__main__":
    main()
