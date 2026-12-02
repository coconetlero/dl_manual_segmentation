"""Run AV + vessel segmentation on one preprocessed image and keep the
probability maps from before thresholding (argmax / > 0.5).

Usage:
    python scripts/infer_av_probabilities.py samples/fundus/rgb/DRIVE_22.png out_probs [device] [model_dir]

Models are loaded from local files in model_dir (default: $VASCX_MODEL_DIR, or
DEFAULT_MODEL_DIR below), using the layout from vascx.inference.model_config:
    artery_vein/av_wsoft_patches_02_finetune.pt
    vessels/vessels_may26.pt
    disc/disc_may26.pt
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

import continuous_trees_strong as seg_trees 
from vascx.inference.inference import (
    _create_inputs,
    iterate_segmentation_disc,
    iterate_segmentation_vessels_and_av,
)
from vascx.inference.model_config import MODEL_DIR_FILES

DEFAULT_MODEL_DIR = Path("/Users/zianfanti/Documents/IIMAS/vascx/models")


def local_model(model_dir: Path, name: str) -> Path:
    path = model_dir / MODEL_DIR_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} model file: {path}")
    return path


def save_channels(probs: np.ndarray, out_dir: Path, prefix: str) -> None:
    for c in range(probs.shape[-1]):
        # Float32 TIFF per channel: (H, W)
        tifffile.imwrite(
            out_dir / f"{prefix}_ch{c}.tif",
            probs[..., c].astype(np.float32),
            photometric="minisblack",
        )

def save_image(image: np.ndarray, out_dir: Path, prefix: str) -> None:
    # Float32 TIFF: (H, W, C)
    tifffile.imwrite(
        out_dir / f"{prefix}.tif",
        image.astype(np.float32),
        photometric="minisblack",
    )

def CLAHE_filter(image: np.ndarray, clip_limit=5.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """Apply CLAHE to the green channel of a fundus image."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel RGB image.")

    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to the L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    
    # Convert back to RGB color space
    lab_clahe = cv2.merge((l_clahe, a, b)) 
    enhanced_image = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    return enhanced_image


def infer_av_probabilities(image_path: Path, av_model, vessels_model, disc_model, device: str):     
    
    data = _create_inputs([image_path])
    for result in iterate_segmentation_vessels_and_av(data, device=device, av_model=av_model, vessels_model=vessels_model):
        av, vessels = result["av"], result["vessels"]
        av_images = av["image"]
        artery_probs = av_images[..., 1] + av_images[..., 3]
        vein_probs = av_images[..., 2] + av_images[..., 3]  
        vessels_probs = vessels["image"][..., 1]

    # Optic disc: same (H, W, C) probabilities, channel 1 = disc
    for disc in iterate_segmentation_disc(data, device=device, model=disc_model):        
        disc_mask = np.argmax(disc["image"], -1).astype(np.uint8) * 255

    return [artery_probs, vein_probs, vessels_probs, disc_mask]


def segment_inference(artery_probs, vein_probs, vessels_probs, img_CLAHE, disc_mask, 
                      sigmas, ext_stop, ext_min_branch, ext_max_len, border_smoothing, 
                      strong_prob, strong_min_len) -> tuple:
    
    od, rad, od_region = seg_trees.od_center(disc_mask)
    res = seg_trees.segment_both(artery_probs, vein_probs, vessels_probs, od)
    tube, fov = seg_trees.compute_tubeness(img_CLAHE, sigmas=sigmas)
    od, rad, od_region = seg_trees.od_center(disc_mask)

    ext_kw = dict(stop=ext_stop, min_branch=ext_min_branch, max_len=ext_max_len)
    new_res = []
    for (out, bridges, info, rej), p, po in [(res[0], artery_probs, vein_probs), (res[1], vein_probs, artery_probs)]:
        # do not extend trunk ends at the disc (they would grow into the OD)
        no_ext = od_region.copy()
        for t in info.get('tree_list', []):
            if t['kept']:
                no_ext |= seg_trees.disk_mask(artery_probs.shape, *t['trunk_root'], 60)
        out, ext, einfo = seg_trees.extend_tips(out, p, po, tube, fov, no_ext, **ext_kw)
        info = dict(info, **{'ext_' + k: v for k, v in einfo.items()})
        new_res.append((out, bridges | ext, info, rej))
    res = new_res


    # strong unconnected pieces (added after the trees of both classes are final)
    isolated = []
    final = []
    for idx, (out, added, info, rej) in enumerate(res):
        p = artery_probs if idx == 0 else vein_probs
        other_out = res[1 - idx][0]
        iso, pieces = seg_trees.strong_isolated_pieces(rej, p, out, other_out, strong_prob, strong_min_len)
        info = dict(info, isolated_pieces=len(pieces), isolated_px=int(iso.sum()))
        info['isolated_list'] = pieces
        isolated.append(iso)
        final.append((out, added, info))
    res = final

    if border_smoothing > 0:
        sm = []
        for (out, added, info), iso in zip(res, isolated):
            trees = seg_trees.smooth_borders(out, border_smoothing)
            iso_s = seg_trees.smooth_borders(iso, border_smoothing) & ~trees if iso.any() else iso
            sm.append((trees | iso_s, added, info))
            isolated[len(sm) - 1] = iso_s
        res = sm
    else:
        res = [(out | iso, added, info) for (out, added, info), iso in zip(res, isolated)]

    artery_mask, vein_mask = res[0][0], res[1][0]
    return artery_mask, vein_mask
    
    


def segment_image(image_path: Path, out_dir: Path, av_model, vessels_model, disc_model,
                  sigmas, ext_stop, ext_min_branch, ext_max_len, border_smoothing, strong_prob,
                  strong_min_len, save_result: bool = False, device: str = "cpu") -> tuple:
    
    artery_probs, vein_probs, vessels_probs, disc_mask = infer_av_probabilities(image_path, av_model, vessels_model, disc_model, device)
    print("AV probabilities:", artery_probs.shape, artery_probs.dtype) 

    img = Image.open(image_path)
    img_CLAHE = CLAHE_filter(np.array(img)) 

    artery_mask, vein_mask = segment_inference(artery_probs, vein_probs, vessels_probs, img_CLAHE, disc_mask, 
                                               sigmas, ext_stop, ext_min_branch, ext_max_len, border_smoothing, 
                                               strong_prob, strong_min_len)

    filename = image_path.stem
    if save_result:
        save_image(artery_probs, out_dir, "art_probs")
        save_image(vein_probs, out_dir, "vei_probs")
        save_image(vessels_probs, out_dir, "vessels_probs")
        Image.fromarray(disc_mask).save(out_dir / "disc_mask.png")
        print(f"Saved outputs to {out_dir}")

    cv2.imwrite(out_dir / f'{filename}_CLAHE.png', img_CLAHE, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return artery_mask, vein_mask
    


def main(image_path: str, out_dir: str, 
         device: str = "cpu", 
         model_dir: str | None = None, 
         save_hidden: bool=False) -> None:
    
    # Convert string arguments from sys.argv properly
    if isinstance(save_hidden, str):
        save_hidden = save_hidden.lower() in ("true", "1", "yes")
    if device == "None" or device == "":
        device = None
    if model_dir == "None" or model_dir == "":
        model_dir = None

    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    model_dir = Path(model_dir or os.environ.get("VASCX_MODEL_DIR") or DEFAULT_MODEL_DIR)
    model_dir = Path(DEFAULT_MODEL_DIR)
    av_model = local_model(model_dir, "av")
    vessels_model = local_model(model_dir, "vessels")
    disc_model = local_model(model_dir, "disc")
    print(f"Using models from {model_dir}")
    
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    
    filename = image_path.stem

    args = dict(
        av_model=av_model,
        vessels_model=vessels_model,
        disc_model=disc_model,
        device=device,
        sigmas=(2.5, 3.5, 4.5, 5.5),
        ext_stop=0.3,
        ext_min_branch=60,
        ext_max_len=1000,
        strong_prob=0.6,
        strong_min_len=100,
        border_smoothing=1.5,
    )
        

    
    if not image_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {image_path}")

    if image_path.is_dir():
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(image_path.iterdir()):
            if not src.is_file():
                continue
            if src.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            dst = out_dir / src.stem
            dst.mkdir(parents=True, exist_ok=True)
            artery_mask, vein_mask = segment_image(src, dst, save_result=save_hidden, **args)
            Image.fromarray((artery_mask * 255).astype(np.uint8)).save(dst / f'{src.stem}_artery_mask.png')
            Image.fromarray((vein_mask * 255).astype(np.uint8)).save(dst / f'{src.stem}_vein_mask.png')
                    
        print(f"Done. Processed folder: {image_path} -> {out_dir}")

    elif image_path.is_file():
        # If out_dir is an existing dir, keep the original filename
        if out_dir.is_dir() and out_dir.name != image_path.stem:
            dst = out_dir / image_path.stem
        else:
            dst = out_dir
        dst.mkdir(parents=True, exist_ok=True)
        artery_mask, vein_mask = segment_image(image_path, dst, save_result=save_hidden, **args)
        Image.fromarray((artery_mask * 255).astype(np.uint8)).save(dst / f'{filename}_artery_mask.png')
        Image.fromarray((vein_mask * 255).astype(np.uint8)).save(dst / f'{filename}_vein_mask.png')
        
    else:
        raise ValueError(f"Input path is neither a file nor a folder: {image_path}")

    print(f"Done. Processed file: {image_path} -> {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("out_dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--save-hidden", action="store_true")
    
    args = parser.parse_args()
    main(args.image_path, args.out_dir, args.device, args.model_dir, args.save_hidden)

