# Part 1 - Hugging Face Hub exploration (script output)

## 1. Searching the Hub

Top-5 most-downloaded models matching 'cifar10':

| Model id | Task | Downloads | Likes |
|---|---|---|---|
| google/ddpm-cifar10-32 | unconditional-image-generation | 27781 | 105 |
| nateraw/vit-base-patch16-224-cifar10 | image-classification | 3453 | 12 |
| edadaltocg/resnet18_cifar10 | image-classification | 2221 | 10 |
| aaraki/vit-base-patch16-224-in21k-finetuned-cifar10 | image-classification | 1809 | 13 |
| akasharidas/ddpm-cifar10-32-dot.in.name | unconditional-image-generation | 1622 | 0 |

Top-5 most-downloaded datasets matching 'cifar10':

| Dataset id | Downloads | Likes |
|---|---|---|
| uoft-cs/cifar10 | 253106 | 144 |
| uoft-cs/cifar100 | 77647 | 77 |
| dingw/corrupt_ood_cifar10 | 10508 | 1 |
| MIT-OL-AI-D/cifar-10-python | 9621 | 1 |
| student/CIFAR-10 | 4900 | 0 |

## 2. Inspecting a model repository: `google/vit-base-patch16-224`

- pipeline_tag : image-classification
- library      : transformers
- downloads    : 12192113   likes: 1066
- tags         : transformers, pytorch, tf, jax, safetensors, vit, image-classification, vision, dataset:imagenet-1k, dataset:imagenet-21k, arxiv:2010.11929, arxiv:2006.03677
- files in repo:
    - .gitattributes (0.0 MB)
    - README.md (0.0 MB)
    - config.json (0.1 MB)
    - flax_model.msgpack (346.3 MB)
    - model.safetensors (346.3 MB)
    - preprocessor_config.json (0.0 MB)
    - pytorch_model.bin (346.4 MB)
    - tf_model.h5 (346.5 MB)
- config.json -> architecture=['ViTForImageClassification'], image_size=224, patch_size=16, hidden_size=768, layers=12, num_labels=1000

## 3. Reading the model card of `google/vit-base-patch16-224`

A model card = README.md with a YAML metadata header + markdown documentation.

**YAML metadata (card.data):**
```yaml
datasets:
- imagenet-1k
- imagenet-21k
license: apache-2.0
tags:
- vision
- image-classification
widget:
- src: https://huggingface.co/datasets/mishig/sample_images/resolve/main/tiger.jpg
  example_title: Tiger
- src: https://huggingface.co/datasets/mishig/sample_images/resolve/main/teapot.jpg
  example_title: Teapot
- src: https://huggingface.co/datasets/mishig/sample_images/resolve/main/palace.jpg
  example_title: Palace
```
**Sections in the card body:** # Vision Transformer (base-sized model) / ## Model description / ## Intended uses & limitations / ### How to use / # model predicts one of the 1000 ImageNet classes / ## Training data / ## Training procedure / ### Preprocessing / ### Pretraining / ## Evaluation results / ### BibTeX entry and citation info

Full card saved to results/part1_example_model_card_vit.md

## 4. Dataset card and loading `uoft-cs/cifar10`

- license: ['unknown'] | task_categories: ['image-classification'] | size_categories: ['10K<n<100K']

```
DatasetDict({
    train: Dataset({
        features: ['img', 'label'],
        num_rows: 50000
    })
    test: Dataset({
        features: ['img', 'label'],
        num_rows: 10000
    })
})
```

Features: {'img': Image(mode=None, decode=True), 'label': ClassLabel(names=['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'])}
Label names (ClassLabel): ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
First example -> image type PngImageFile, size (32, 32), mode RGB, label 0 = 'airplane'

## 5. Working with a Dataset object

Class distribution (train): airplane=5000, automobile=5000, bird=5000, cat=5000, deer=5000, dog=5000, frog=5000, horse=5000, ship=5000, truck=5000
- select(range(1000))                       -> 1000 rows
- filter(label == cat) on those 1000        -> 87 rows
- map(add 'mean_pixel' column)              -> columns ['img', 'label', 'mean_pixel'], first value 125.40
- train_test_split(0.2, stratified)         -> train 800, test 200
- with_format('torch')[0]['img']            -> tensor (3, 32, 32), dtype torch.uint8
- streaming=True (no full download), take(3) -> labels ['cat', 'ship', 'ship']

## 6. Caching CIFAR-10 as NumPy arrays for Parts 2-4

- x_train: shape (50000, 32, 32, 3), dtype uint8
- y_train: shape (50000,), dtype int64
- x_test: shape (10000, 32, 32, 3), dtype uint8
- y_test: shape (10000,), dtype int64
