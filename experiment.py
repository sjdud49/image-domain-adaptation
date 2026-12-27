"""Unsupervised domain adaptation: MNIST -> USPS with Deep CORAL."""
import argparse
import copy
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        features = self.encoder(x)
        return self.classifier(features), features


def covariance(x):
    # Each row is one example; columns are learned features.
    if x.shape[0] < 2:
        raise ValueError("CORAL needs at least 2 samples per domain")
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.T @ centered / (x.shape[0] - 1)


def coral_loss(source, target):
    # Deep CORAL aligns covariance matrices (second-order feature statistics).
    d = source.shape[1]
    return (covariance(source) - covariance(target)).square().sum() / (4 * d * d)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_data(args):
    if args.synthetic:
        g = torch.Generator().manual_seed(args.seed)
        x = torch.randn(128, 1, 28, 28, generator=g)
        y = torch.randint(10, (128,), generator=g)
        split = lambda a, b: TensorDataset(x[a:b], y[a:b])
        return split(0, 48), split(0, 48), split(48, 64), split(64, 80), split(80, 112), split(112, 128)
    from torchvision import datasets, transforms as T
    norm = [T.ToTensor(), T.Normalize((0.5,), (0.5,))]
    clean = T.Compose([T.Resize((28, 28))] + norm)
    augmented = T.Compose([T.Resize((28, 28)), T.RandomAffine(15, translate=(0.1, 0.1),
                scale=(0.8, 1.2)), T.ColorJitter(brightness=0.3, contrast=0.3)] + norm)
    s = datasets.MNIST(args.data, train=True, download=True, transform=clean)
    sa = datasets.MNIST(args.data, train=True, download=False, transform=augmented)
    st = datasets.MNIST(args.data, train=False, download=True, transform=clean)
    # USPS training images are accessible without using their labels in the optimizer.
    t = datasets.USPS(args.data, train=True, download=True, transform=clean)
    tt = datasets.USPS(args.data, train=False, download=True, transform=clean)
    idx = torch.randperm(len(s), generator=torch.Generator().manual_seed(args.seed)).tolist()
    train_idx, val_idx = idx[5000:], idx[:5000]
    if args.quick:
        train_idx, val_idx = train_idx[:1024], val_idx[:256]
        st, t, tt = Subset(st, range(256)), Subset(t, range(1024)), Subset(tt, range(256))
    return Subset(s, train_idx), Subset(sa, train_idx), Subset(s, val_idx), st, t, tt


def loader(ds, args, shuffle=False, drop_last=False, offset=0):
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=drop_last,
                      generator=torch.Generator().manual_seed(args.seed + offset), num_workers=0)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    correct = count = 0
    total_loss = 0.
    for x, y in dl:
        logits, _ = model(x.to(device))
        y = y.to(device)
        correct += (logits.argmax(1) == y).sum().item()
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        count += y.numel()
    return 100 * correct / count, total_loss / count


def train(method, initial, source, val, target, args, device, history):
    seed_all(args.seed)
    model = copy.deepcopy(initial).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_acc, best = -1., None
    for epoch in range(args.epochs):
        model.train()
        sdl = loader(source, args, True, True, epoch)
        tdl = loader(target, args, True, True, 1000 + epoch)
        target_iter = iter(tdl) if method == "coral" else None
        ce_total = align_total = steps = 0
        for xs, ys in sdl:
            opt.zero_grad()
            logits, fs = model(xs.to(device))
            ce = nn.functional.cross_entropy(logits, ys.to(device))
            align = torch.zeros((), device=device)
            if method == "coral":
                try:
                    xt, _unused_label = next(target_iter)
                except StopIteration:
                    target_iter = iter(tdl)
                    xt, _unused_label = next(target_iter)
                # Target labels are deliberately not used: unsupervised adaptation.
                _, ft = model(xt.to(device))
                align = coral_loss(fs, ft)
            loss = ce + args.coral_weight * align
            loss.backward()
            opt.step()
            ce_total += ce.item()
            align_total += align.item()
            steps += 1
        acc, val_loss = evaluate(model, loader(val, args), device)
        history.append(dict(method=method, epoch=epoch + 1, source_ce=ce_total / steps,
             coral_loss=align_total / steps, source_val_accuracy=acc, source_val_loss=val_loss))
        # No target labels, including target test labels, select a checkpoint.
        if acc > best_acc:
            best_acc, best = acc, copy.deepcopy(model.state_dict())
        print(method, epoch + 1, "source validation:", round(acc, 2))
    model.load_state_dict(best)
    return model


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--coral-weight", type=float, default=100.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    if args.batch_size < 2 or args.epochs < 1 or args.lr <= 0 or args.coral_weight < 0:
        p.error("Need batch-size >= 2, positive epochs/lr and nonnegative CORAL weight.")
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s, sa, val, st, t, tt = get_data(args)
    if args.batch_size > min(len(s), len(t)):
        p.error("batch-size exceeds a training domain; use a smaller value.")
    # Same initial weights and source split across all three methods.
    initial = DigitCNN()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history, rows = [], []
    for method, source in [("source_only", s), ("augmentation", sa), ("coral", s)]:
        model = train(method, initial, source, val, t, args, device, history)
        # Independent source and target test sets are evaluated after training.
        src, sl = evaluate(model, loader(st, args), device)
        tgt, tl = evaluate(model, loader(tt, args), device)
        rows.append(dict(method=method, source_accuracy_pct=src, target_accuracy_pct=tgt,
                         source_loss=sl, target_loss=tl, gap_pp=src-tgt))
        torch.save(model.cpu().state_dict(), out / (method + ".pt"))
        print(rows[-1])
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "history.csv", history)
    (out / "config.json").write_text(json.dumps(dict(vars(args), torch=str(torch.__version__), device=device,
        source_train=len(s), source_validation=len(val), target_unlabeled_train=len(t),
        source_test=len(st), target_test=len(tt)), indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    positions = list(range(len(rows)))
    ax.bar([x-.18 for x in positions], [r["source_accuracy_pct"] for r in rows], .36, label="Source")
    ax.bar([x+.18 for x in positions], [r["target_accuracy_pct"] for r in rows], .36, label="Target")
    ax.set_xticks(positions, [r["method"] for r in rows])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
