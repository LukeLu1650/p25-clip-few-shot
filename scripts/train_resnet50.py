"""Fine-tune an ImageNet ResNet-50 on the shared few-shot splits."""
import argparse
import csv
import os
import platform
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from run_experiment import Images, TEMPLATES, digest, load_shared_manifest, write_json


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(TEMPLATES), required=True)
    p.add_argument("--shots", type=int, choices=[1, 2, 4, 8, 16], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--manifest-dir", type=Path, default=Path("manifests"))
    p.add_argument("--eurosat-manifests", type=Path, default=Path("data/manifests"))
    p.add_argument("--output-root", type=Path, default=Path("results/resnet50-raw"))
    p.add_argument("--download", action="store_true", help="Allow dataset downloads")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--val-shots", type=int, default=4)
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.val_shots) < 1 or not 0 < args.lr < float("inf"):
        p.error("epochs, batch size, validation budget, and learning rate must be positive")
    return args


def main():
    args = arguments()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; specify --device cpu for a CPU run")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    manifest = load_shared_manifest(args)
    weights = ResNet50_Weights.IMAGENET1K_V2
    config = dict(method="resnet50", dataset=args.dataset, shots=args.shots, seed=args.seed,
                  weights=weights.name, fit="layer4_and_fc_frozen_batchnorm_stats_v1",
                  epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  val_shots=args.val_shots, split_seed=args.split_seed, device=args.device,
                  manifest_sha256=digest(manifest))
    out = args.output_root / args.dataset / f"k{args.shots}_seed{args.seed}_{digest(config)[:12]}"
    if (out / "metrics.json").exists():
        print(f"Completed run exists: {out}. Skipping.")
        return

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    start = time.perf_counter()
    model = resnet50(weights=weights)
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    class_count = len(manifest["classes"])
    model.fc = nn.Linear(model.fc.in_features, class_count)
    model = model.to(args.device).eval()  # Keep BatchNorm running statistics fixed on tiny batches.
    trainable = [p for p in model.parameters() if p.requires_grad]
    synchronize()
    load_seconds = time.perf_counter() - start

    def loader(split):
        train = split == "train"
        generator = torch.Generator().manual_seed(args.seed) if train else None
        return DataLoader(Images(manifest[split], args.data_root, weights.transforms()),
                          batch_size=args.batch_size, shuffle=train, generator=generator)

    @torch.no_grad()
    def predictions(split):
        pairs = []
        for images, labels in loader(split):
            guesses = model(images.to(args.device)).argmax(dim=1).cpu().tolist()
            pairs.extend(zip(labels.tolist(), guesses))
        return pairs

    start = time.perf_counter()
    train = loader("train")
    optimizer = torch.optim.SGD(trainable, lr=args.lr, momentum=0.9, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    best_correct, best_state, best_epoch = -1, None, None
    validation_curve = []
    for epoch in range(1, args.epochs + 1):
        for images, labels in train:
            optimizer.zero_grad(set_to_none=True)
            # Earlier stages are frozen and their activations do not require gradients.
            loss = criterion(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        val = predictions("val")
        correct = sum(label == guess for label, guess in val)
        validation_curve.append(100 * correct / len(val))
        if correct > best_correct:
            best_correct, best_epoch = correct, epoch
            best_state = deepcopy({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                                   if name.startswith(("layer4.", "fc."))})
        print(f"Epoch {epoch}/{args.epochs}: validation {validation_curve[-1]:.2f}%", flush=True)
    model.load_state_dict(best_state, strict=False)
    synchronize()
    adaptation_seconds = time.perf_counter() - start

    start = time.perf_counter()
    test = predictions("test")
    if len(test) != len(manifest["test"]):
        raise ValueError("Unexpected test prediction count")
    accuracy = 100 * sum(label == guess for label, guess in test) / len(test)
    synchronize()
    evaluation_seconds = time.perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions_r0.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "label", "prediction"])
        writer.writerows((row["path"], label, guess) for row, (label, guess) in zip(manifest["test"], test))
    torch.save(best_state, out / "adapted_layers.pt")
    write_json(out / "metrics.json", dict(
        status="complete", timestamp_utc=datetime.now(timezone.utc).isoformat(), config=config,
        protocol=manifest["protocol"], pool_sha256=manifest["pool_sha256"],
        label_budget={key: len(manifest[key]) for key in ("train", "val", "test")},
        accuracy={"0": accuracy}, trainable_parameters=sum(p.numel() for p in trainable),
        selected=dict(epoch=best_epoch, validation_accuracy=validation_curve[best_epoch - 1]),
        validation_curve=validation_curve,
        timing=dict(model_load_seconds=load_seconds, cold_adaptation_seconds=adaptation_seconds,
                    evaluation_seconds={"0": evaluation_seconds}),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         torchvision=torchvision.__version__, cuda=torch.version.cuda,
                         hardware=torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor())))
    print(f"{out}: test top-1 accuracy {accuracy:.2f}%", flush=True)


if __name__ == "__main__":
    main()
