#!/usr/bin/env python3
"""
Generate dual counterfactuals (both sex AND scanner shift) for PadChest images.

Uses the VAE model trained on sex+scanner to generate images with both attributes flipped.
Saves to: counterfactual-images/dual/{original_sex}_{original_scanner}/

Usage:
    python save_padchest_dual_cf.py --vae_path /path/to/checkpoint.pt --loader test
"""

import sys

from pathlib import Path
from tqdm import tqdm
import argparse
import torch
import numpy as np
from PIL import Image

from causal_models.train_setup import load_vae_and_module
from causal_models.trainer import preprocess_batch

from config.paths import CF_IMAGES_DIR, CHECKPOINTS_DIR


def dual_counterfactuals(
    model,
    batch,
    args,
    partial_abduct=None,
    u_t=1.0,
    t=0.8,
):
    """Generate counterfactuals with both sex and scanner flipped."""
    model.cuda()
    results = {}
    pa = {k: batch[k] for k in args.parents_x}
    _pa = torch.cat([pa[k] for k in args.parents_x], dim=1)
    _pa = (
        _pa[..., None, None]
        .repeat(1, 1, *(args.input_res,) * 2)
        .to(args.device)
        .float()
    )

    zs = model.abduct(x=batch["x"].cuda(), parents=_pa.cuda(), t=1e-5)
    if model.cond_prior:
        zs = [zs[j]["z"] for j in range(len(zs))]
    if partial_abduct is not None:
        zs = zs[:partial_abduct]

    px_loc, px_scale = model.forward_latents(zs, parents=_pa, t=t)

    # Flip BOTH sex and scanner
    cf_pa = {k: pa[k] for k in args.parents_x}
    cf_pa["scanner"] = 1 - cf_pa["scanner"]
    cf_pa["sex"] = 1 - cf_pa["sex"]

    _cf_pa = torch.cat([cf_pa[k] for k in args.parents_x], dim=1)
    _cf_pa = (
        _cf_pa[..., None, None]
        .repeat(1, 1, *(args.input_res,) * 2)
        .to(args.device)
        .float()
    )

    cf_loc, cf_scale = model.forward_latents(zs, parents=_cf_pa.cuda(), t=t)
    px_loc, px_scale = model.forward_latents(latents=zs, parents=_pa)
    cf_loc, cf_scale = model.forward_latents(latents=zs, parents=_cf_pa)

    u = (batch["x"] - px_loc) / px_scale.clamp(min=1e-12)
    cf_scale = cf_scale * u_t
    cf_x = torch.clamp(cf_loc + cf_scale * u, min=-1, max=1)
    
    results["DE"] = cf_x.cpu()
    results["REC"] = px_loc.cpu()
    results["GT"] = batch["x"].cpu()
    results["original_sex"] = pa["sex"]
    results["original_scanner"] = pa["scanner"]

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vae_path",
        default=str(Path(CHECKPOINTS_DIR) / "dscm" / "sex_scanner" / "beta3fixed" / "checkpoint.pt"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(Path(CF_IMAGES_DIR) / "dual"),
    )
    parser.add_argument("--loader", default="test", type=str, choices=["train", "valid", "test", "all"])
    parser.add_argument("--skip_existing", action="store_true", default=True)
    parser.add_argument("--required_ids_file", type=str, default=None,
                        help="File containing list of required image IDs (one per line)")
    parsed_args = parser.parse_args()

    # Load required IDs if specified
    required_ids = None
    if parsed_args.required_ids_file:
        with open(parsed_args.required_ids_file, 'r') as f:
            required_ids = set(line.strip() for line in f)
        print(f"Loaded {len(required_ids)} required image IDs from {parsed_args.required_ids_file}")

    print(f"Loading VAE from: {parsed_args.vae_path}")
    vae, dataloader, args = load_vae_and_module(parsed_args.vae_path)
    print(f"VAE loaded. Parents: {args.parents_x}")

    if parsed_args.loader == "all":
        splits = ["train", "valid", "test"]
    else:
        splits = [parsed_args.loader]

    output_base = Path(parsed_args.output_dir)
    
    # Create subdirs for each original (sex, scanner) combination
    # Files will be organized by original attributes
    subdirs = {
        (0, 0): output_base / "female_phillips",  # sex=0 is female, scanner=0 is phillips
        (0, 1): output_base / "female_imaging",   # sex=0 is female, scanner=1 is imaging
        (1, 0): output_base / "male_phillips",    # sex=1 is male, scanner=0 is phillips
        (1, 1): output_base / "male_imaging",     # sex=1 is male, scanner=1 is imaging
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)
    
    print(f"\nOutput directories created under: {output_base}")
    for k, v in subdirs.items():
        sex_str = "male" if k[0] == 1 else "female"
        scanner_str = "imaging" if k[1] == 1 else "phillips"
        print(f"  {sex_str}_{scanner_str}: {v}")

    total_saved = 0
    total_skipped = 0
    total_not_required = 0

    for split in splits:
        print(f"\n{'='*60}")
        print(f"Processing {split} split")
        print(f"{'='*60}")
        
        loader = dataloader[split]
        
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Generating dual CFs ({split})"):
                batch = preprocess_batch(args, batch, expand_pa=False)
                
                # Check which images in batch are required
                batch_indices_to_process = []
                for j in range(len(batch["shortpath"])):
                    img_id = batch["shortpath"][j]
                    if img_id.endswith('.png'):
                        img_id = img_id[:-4] + '.png'  # Ensure .png extension
                    else:
                        img_id = img_id + '.png'
                    
                    if required_ids is None or img_id in required_ids:
                        batch_indices_to_process.append(j)
                    else:
                        total_not_required += 1
                
                if not batch_indices_to_process:
                    continue
                
                # Generate dual counterfactuals for entire batch
                out_d = dual_counterfactuals(model=vae, batch=batch, args=args, u_t=1.0)
                cf_x = (out_d["DE"] + 1) / 2.0  # Rescale from [-1, 1] to [0, 1]
                
                for j in batch_indices_to_process:
                    # Get original attributes
                    orig_sex = int(out_d["original_sex"][j].item())
                    orig_scanner = int(out_d["original_scanner"][j].item())
                    
                    # Get filename (without extension)
                    short_path = batch["shortpath"][j]
                    if short_path.endswith('.png'):
                        short_path = short_path[:-4]
                    
                    # Determine output directory based on original attributes
                    subdir = subdirs[(orig_sex, orig_scanner)]
                    filename = subdir / f"{short_path}.png"
                    
                    # Skip if exists
                    if parsed_args.skip_existing and filename.exists():
                        total_skipped += 1
                        continue
                    
                    # Save image
                    filename.parent.mkdir(parents=True, exist_ok=True)
                    img = Image.fromarray(np.uint8(cf_x[j, 0].numpy() * 255), "L")
                    img.save(str(filename))
                    total_saved += 1

    print(f"\n{'='*60}")
    print(f"COMPLETE")
    print(f"  Total saved: {total_saved}")
    print(f"  Total skipped (existing): {total_skipped}")
    print(f"  Total skipped (not required): {total_not_required}")
    print(f"  Output: {output_base}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
