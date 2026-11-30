"""
Part 4 - Visualizing Feature Maps and Grad-CAM Explanations.

1. Feature map visualization across stem (32x32), stage 1 (32x32), stage 2
   (16x16), and stage 3 (8x8) of our trained ResCNN (results/rescnn_bn_aug.pt).
2. Grad-CAM implemented from scratch using forward & backward hooks:
     alpha_k^c = mean_{i,j} (d y^c / d A^k_{i,j})
     L_GradCAM^c = ReLU( sum_k alpha_k^c * A^k )
   Visualized on 8 CIFAR-10 test images for both ResCNN (32x32) and
   fine-tuned MobileNetV3-Small (96x96).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import (CLASSES, RESULTS_DIR, ResOrPlainCNN, load_cifar10_numpy,
                    normalize)
from part3_transfer_learning import build_mobilenet, prep_imagenet


class GradCAM:
    """Minimal Grad-CAM using forward and backward hooks on a target conv layer."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._save_act)
        self._bh = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _mod, _inp, out):
        self.activations = out.detach()

    def _save_grad(self, _mod, _gin, gout):
        self.gradients = gout[0].detach()

    def __call__(self, x_norm, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x_norm)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)     # 1, C, 1, 1
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # 1, 1, H, W
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x_norm.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, torch.softmax(logits, 1)[0, class_idx].item()

    def remove(self):
        self._fh.remove()
        self._bh.remove()


def visualize_feature_maps(rescnn, data):
    """Capture activations from stem, stage 0, stage 1, stage 2 on one test image."""
    img_uint8 = data["x_test"][7]  # frog / clear object
    x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)

    acts = {}
    hooks = [
        rescnn.stem.register_forward_hook(lambda m, i, o: acts.setdefault("Stem (32x32)", o.detach())),
        rescnn.stages[0].register_forward_hook(lambda m, i, o: acts.setdefault("Stage 1 (32x32)", o.detach())),
        rescnn.stages[1].register_forward_hook(lambda m, i, o: acts.setdefault("Stage 2 (16x16)", o.detach())),
        rescnn.stages[2].register_forward_hook(lambda m, i, o: acts.setdefault("Stage 3 (8x8)", o.detach())),
    ]
    with torch.no_grad():
        rescnn(normalize(x))
    for h in hooks:
        h.remove()

    fig, ax = plt.subplots(4, 9, figsize=(13, 6.2))
    for r, (name, feat) in enumerate(acts.items()):
        ax[r, 0].imshow(img_uint8); ax[r, 0].axis("off")
        ax[r, 0].set_title(f"{name}\n({feat.shape[1]} ch)" if r > 0 else f"Input 32x32\n({CLASSES[data['y_test'][7]]})", fontsize=8)
        # pick top 8 most active channels
        top_ch = feat[0].mean(dim=(1, 2)).argsort(descending=True)[:8]
        for c, ch in enumerate(top_ch):
            fm = feat[0, ch].numpy()
            ax[r, c + 1].imshow(fm, cmap="viridis"); ax[r, c + 1].axis("off")
            if r == 0:
                ax[r, c + 1].set_title(f"ch {int(ch)}", fontsize=8)
            elif c == 0:
                ax[r, c + 1].set_title(name, fontsize=8, loc="left")
    plt.suptitle("Intermediate Feature Maps Across ResCNN Stages")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_feature_maps.png", dpi=120)
    plt.close()


def visualize_gradcam(rescnn, mobilenet, data):
    indices = [0, 1, 3, 6, 7, 10, 12, 16]
    cam_res = GradCAM(rescnn, rescnn.stages[-1][-1].conv2)
    cam_mob = GradCAM(mobilenet, mobilenet.features[-1])

    fig, ax = plt.subplots(3, len(indices), figsize=(2.2 * len(indices), 6.8))
    for c, idx in enumerate(indices):
        img_uint8 = data["x_test"][idx]
        true_lbl = CLASSES[data["y_test"][idx]]
        x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)

        # Row 0: original
        ax[0, c].imshow(img_uint8); ax[0, c].axis("off")
        ax[0, c].set_title(f"True: {true_lbl}", fontsize=8.5)

        # Row 1: ResCNN Grad-CAM
        hm_r, pred_r, conf_r = cam_res(normalize(x))
        ax[1, c].imshow(img_uint8)
        ax[1, c].imshow(hm_r, cmap="jet", alpha=0.45)
        ax[1, c].axis("off")
        ok_r = CLASSES[pred_r] == true_lbl
        ax[1, c].set_title(f"ResCNN: {CLASSES[pred_r]}\n({conf_r:.2f})",
                           fontsize=8, color="green" if ok_r else "red")

        # Row 2: MobileNetV3 Grad-CAM
        x_m = prep_imagenet(x, train_mode=False)
        hm_m, pred_m, conf_m = cam_mob(x_m)
        ax[2, c].imshow(img_uint8)
        ax[2, c].imshow(hm_m, cmap="jet", alpha=0.45, extent=(0, 32, 32, 0))
        ax[2, c].axis("off")
        ok_m = CLASSES[pred_m] == true_lbl
        ax[2, c].set_title(f"MobileNet: {CLASSES[pred_m]}\n({conf_m:.2f})",
                           fontsize=8, color="green" if ok_m else "red")

    cam_res.remove()
    cam_mob.remove()
    ax[0, 0].set_ylabel("Original", fontsize=9)
    ax[1, 0].set_ylabel("ResCNN Grad-CAM", fontsize=9)
    ax[2, 0].set_ylabel("MobileNetV3 Grad-CAM", fontsize=9)
    plt.suptitle("Grad-CAM Explanations on CIFAR-10 Test Images (green=correct, red=wrong)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_gradcam.png", dpi=120)
    plt.close()


def main():
    data = load_cifar10_numpy()

    rescnn = ResOrPlainCNN(depths=(2, 2, 2), widths=(16, 32, 64), residual=True, use_bn=True)
    res_ckpt = f"{RESULTS_DIR}/rescnn_bn_aug.pt"
    assert os.path.exists(res_ckpt), "Run part2_bn_and_augmentation.py first!"
    rescnn.load_state_dict(torch.load(res_ckpt, map_location="cpu"))
    rescnn.eval()

    mobilenet = build_mobilenet(partial_finetune=True)
    mob_ckpt = f"{RESULTS_DIR}/mobilenetv3_finetuned.pt"
    assert os.path.exists(mob_ckpt), "Run part3_transfer_learning.py first!"
    mobilenet.load_state_dict(torch.load(mob_ckpt, map_location="cpu"))
    mobilenet.eval()

    visualize_feature_maps(rescnn, data)
    visualize_gradcam(rescnn, mobilenet, data)
    print("Saved results/part4_feature_maps.png and results/part4_gradcam.png")


if __name__ == "__main__":
    main()

