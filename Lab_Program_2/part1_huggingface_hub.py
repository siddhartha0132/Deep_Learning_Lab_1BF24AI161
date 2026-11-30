"""
Part 1 - Introduction to the Hugging Face Hub, dataset loading and model cards.

What this script demonstrates
  1. Searching the Hub programmatically (HfApi.list_models / list_datasets)
  2. Inspecting a model repository (model_info, files, downloading config.json)
  3. Reading a *model card* (ModelCard.load -> YAML metadata + markdown body)
  4. Reading a *dataset card* and loading CIFAR-10 with `datasets.load_dataset`
  5. Working with a Dataset: features, ClassLabel, indexing, select, filter,
     map, train_test_split, with_format("torch"), streaming
  6. Caching CIFAR-10 as NumPy arrays for the later parts

A model card for the CNN we train ourselves is generated in Part 4.
Everything printed is also saved to results/part1_hub_exploration.md
"""

import common  # sets HF_HOME to ./data/hf_home  # noqa: F401
from common import CIFAR_ID, RESULTS_DIR, load_cifar10_numpy

import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from huggingface_hub import DatasetCard, HfApi, ModelCard, hf_hub_download

EXAMPLE_MODEL = "google/vit-base-patch16-224"
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


def section(title):
    log(f"\n## {title}\n")


def main():
    api = HfApi()

    # ------------------------------------------------------------------ 1
    section("1. Searching the Hub")
    log("Top-5 most-downloaded models matching 'cifar10':\n")
    log("| Model id | Task | Downloads | Likes |\n|---|---|---|---|")
    for m in api.list_models(search="cifar10", sort="downloads", limit=5):
        log(f"| {m.id} | {m.pipeline_tag} | {m.downloads} | {m.likes} |")
    log("\nTop-5 most-downloaded datasets matching 'cifar10':\n")
    log("| Dataset id | Downloads | Likes |\n|---|---|---|")
    for d in api.list_datasets(search="cifar10", sort="downloads", limit=5):
        log(f"| {d.id} | {d.downloads} | {d.likes} |")

    # ------------------------------------------------------------------ 2
    section(f"2. Inspecting a model repository: `{EXAMPLE_MODEL}`")
    info = api.model_info(EXAMPLE_MODEL, files_metadata=True)
    log(f"- pipeline_tag : {info.pipeline_tag}")
    log(f"- library      : {info.library_name}")
    log(f"- downloads    : {info.downloads}   likes: {info.likes}")
    log(f"- tags         : {', '.join(info.tags[:12])}")
    log("- files in repo:")
    for s in info.siblings:
        size = f"{s.size / 1e6:.1f} MB" if s.size else "?"
        log(f"    - {s.rfilename} ({size})")
    cfg_path = hf_hub_download(EXAMPLE_MODEL, "config.json")
    cfg = json.load(open(cfg_path))
    log(f"- config.json -> architecture={cfg['architectures']}, image_size={cfg['image_size']}, "
        f"patch_size={cfg['patch_size']}, hidden_size={cfg['hidden_size']}, "
        f"layers={cfg['num_hidden_layers']}, num_labels={len(cfg['id2label'])}")

    # ------------------------------------------------------------------ 3
    section(f"3. Reading the model card of `{EXAMPLE_MODEL}`")
    card = ModelCard.load(EXAMPLE_MODEL)
    log("A model card = README.md with a YAML metadata header + markdown documentation.\n")
    log("**YAML metadata (card.data):**\n```yaml\n" + card.data.to_yaml() + "\n```")
    headings = [ln.strip() for ln in card.text.splitlines() if ln.startswith("#")]
    log("**Sections in the card body:** " + " / ".join(headings))
    with open(f"{RESULTS_DIR}/part1_example_model_card_vit.md", "w") as f:
        f.write(str(card))
    log(f"\nFull card saved to results/part1_example_model_card_vit.md")

    # ------------------------------------------------------------------ 4
    section(f"4. Dataset card and loading `{CIFAR_ID}`")
    dcard = DatasetCard.load(CIFAR_ID)
    meta = dcard.data.to_dict()
    log(f"- license: {meta.get('license')} | task_categories: {meta.get('task_categories')} | "
        f"size_categories: {meta.get('size_categories')}")
    ds = load_dataset(CIFAR_ID)
    log("\n```\n" + str(ds) + "\n```")
    feats = ds["train"].features
    log(f"\nFeatures: {feats}")
    names = feats["label"].names
    log(f"Label names (ClassLabel): {names}")
    ex = ds["train"][0]
    log(f"First example -> image type {type(ex['img']).__name__}, size {ex['img'].size}, "
        f"mode {ex['img'].mode}, label {ex['label']} = '{feats['label'].int2str(ex['label'])}'")

    # ------------------------------------------------------------------ 5
    section("5. Working with a Dataset object")
    counts = Counter(ds["train"]["label"])
    log("Class distribution (train): " + ", ".join(f"{names[k]}={v}" for k, v in sorted(counts.items())))
    small = ds["train"].select(range(1000))
    log(f"- select(range(1000))                       -> {len(small)} rows")
    cats = small.filter(lambda e: e["label"] == names.index("cat"))
    log(f"- filter(label == cat) on those 1000        -> {len(cats)} rows")
    mapped = small.map(lambda e: {"mean_pixel": float(np.asarray(e["img"]).mean())})
    log(f"- map(add 'mean_pixel' column)              -> columns {mapped.column_names}, "
        f"first value {mapped[0]['mean_pixel']:.2f}")
    split = small.train_test_split(test_size=0.2, seed=0, stratify_by_column="label")
    log(f"- train_test_split(0.2, stratified)         -> train {len(split['train'])}, test {len(split['test'])}")
    tdat = small.with_format("torch")
    log(f"- with_format('torch')[0]['img']            -> tensor {tuple(tdat[0]['img'].shape)}, "
        f"dtype {tdat[0]['img'].dtype}")
    stream = load_dataset(CIFAR_ID, split="test", streaming=True)
    first3 = [names[e["label"]] for e in stream.take(3)]
    log(f"- streaming=True (no full download), take(3) -> labels {first3}")

    # sample grid: 8 images per class
    fig, ax = plt.subplots(10, 8, figsize=(8, 10.5))
    labels = np.asarray(ds["train"]["label"][:5000])
    for c in range(10):
        for j, i in enumerate(np.where(labels == c)[0][:8]):
            ax[c, j].imshow(ds["train"][int(i)]["img"]); ax[c, j].axis("off")
        ax[c, 0].set_title(names[c], fontsize=8, loc="left")
    plt.suptitle("CIFAR-10 samples loaded from the Hugging Face Hub")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part1_cifar10_samples.png", dpi=110)
    plt.close()

    # ------------------------------------------------------------------ 6
    section("6. Caching CIFAR-10 as NumPy arrays for Parts 2-4")
    d = load_cifar10_numpy()
    for k, v in d.items():
        log(f"- {k}: shape {v.shape}, dtype {v.dtype}")

    with open(f"{RESULTS_DIR}/part1_hub_exploration.md", "w") as f:
        f.write("# Part 1 - Hugging Face Hub exploration (script output)\n" + "\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()

