import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import math
import copy
import logging
import argparse
from importlib import reload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import load_dtu_subjects
from function import DTUFeatureDataset, align_subject_eeg, ensure_dir, save_checkpoint, load_checkpoint
from model import MyNet, LayerWeightNorm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Current device is", device)


def build_logger(sub_id, log_path, win_time):
    reload(logging)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logfile = ensure_dir(log_path) + "/Train" + str(win_time) + "s_sub" + str(sub_id) + ".log"
    with open(logfile, 'w') as f:
        f.write("epoch, acc\n")
    fh = logging.FileHandler(logfile, mode='w')
    fh.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    return logger


class AADTrainer:
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        lr,
        weight_decay,
        max_epoch,
        weight_constraint,
        class_weights=None,
        adabn_alpha=0.0,
    ):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.weight_constraint = weight_constraint
        self.optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epoch, eta_min=lr * 0.05
        )
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.adabn_alpha = float(adabn_alpha)

    def train_epoch(self, args):
        self.model.train()
        cls_losses, train_accs = [], []
        for eeg_batch, text_batch, label_batch in self.train_loader:
            eeg_batch = eeg_batch.to(device).float()
            text_batch = text_batch.to(device).float()
            label_batch = label_batch.squeeze(-1).to(device).long()

            if args.clip_loss_weight > 0:
                logits, eeg_global, text_global = self.model(eeg_batch, text_batch, return_clip_features=True)
                nll_loss = self.criterion(logits, label_batch)
                sim = args.clip_logit_scale * (eeg_global @ text_global.t())
                targets = torch.arange(sim.size(0), device=sim.device)
                clip_loss = 0.5 * (F.cross_entropy(sim, targets) + F.cross_entropy(sim.t(), targets))
                total_loss = nll_loss + args.clip_loss_weight * clip_loss
            else:
                logits = self.model(eeg_batch, text_batch)
                nll_loss = self.criterion(logits, label_batch)
                total_loss = nll_loss

            preds = logits.argmax(dim=1)
            train_accs.append((preds == label_batch).float().mean().item())
            cls_losses.append(nll_loss.item())

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            if self.weight_constraint is not None:
                self.weight_constraint.apply(self.model)

        return float(np.mean(cls_losses)), float(np.mean(train_accs) * 100.0)

    def _adapt_bn_stats(self, alpha):
        src_stats = {}
        bn_modules = []
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                bn_modules.append((name, m))
                src_stats[name] = (
                    m.running_mean.detach().clone(),
                    m.running_var.detach().clone(),
                    m.num_batches_tracked.detach().clone(),
                    m.momentum,
                )
                m.reset_running_stats()
                m.momentum = None
                m.train()

        with torch.no_grad():
            for eeg_batch, text_batch, _ in self.test_loader:
                _ = self.model(eeg_batch.to(device).float(), text_batch.to(device).float())

        for name, m in bn_modules:
            s_m, s_v, _, s_mom = src_stats[name]
            t_m = m.running_mean.detach().clone()
            t_v = m.running_var.detach().clone()
            m.running_mean.copy_((1.0 - alpha) * s_m + alpha * t_m)
            m.running_var.copy_((1.0 - alpha) * s_v + alpha * t_v)
            m.momentum = s_mom
        return bn_modules, src_stats

    def _restore_bn_stats(self, bn_modules, src_stats):
        for name, m in bn_modules:
            s_m, s_v, s_n, s_mom = src_stats[name]
            m.running_mean.copy_(s_m)
            m.running_var.copy_(s_v)
            m.num_batches_tracked.copy_(s_n)
            m.momentum = s_mom

    def evaluate(self):
        bn_backup = None
        if self.adabn_alpha > 0.0:
            bn_backup = self._adapt_bn_stats(self.adabn_alpha)

        self.model.eval()
        losses, correct, total = [], 0, 0
        with torch.no_grad():
            for eeg_batch, text_batch, target in self.test_loader:
                eeg_batch = eeg_batch.to(device).float()
                text_batch = text_batch.to(device).float()
                target = target.squeeze(-1).to(device).long()
                logits = self.model(eeg_batch, text_batch)
                loss = self.criterion(logits, target)
                preds = logits.argmax(dim=1)
                losses.append(loss.item())
                correct += (preds == target).sum().item()
                total += target.size(0)

        if bn_backup is not None:
            self._restore_bn_stats(*bn_backup)

        return float(np.mean(losses)), float(correct / total * 100.0)

    def fit(self, args, testsub_id):
        subject_name = 'S' + str(testsub_id)
        best_epoch = 0
        best_acc = 0.0
        stale = 0

        for epoch in range(1, args.max_epoch + 1):
            train_loss, train_acc = self.train_epoch(args)
            self.scheduler.step()
            val_loss, val_acc = self.evaluate()
            print(
                f"TestSub: {subject_name} Epoch {epoch:2d} | "
                f"LR {self.optimizer.param_groups[0]['lr']:.4f}/{args.lr:.4f} | "
                f"Train Loss {train_loss:.4f} | Valid Loss {val_loss:.4f} | "
                f"Train Acc {train_acc:.4f} | Valid Acc {val_acc:.4f}"
            )
            if val_acc > best_acc:
                save_checkpoint(args, subject_name, best_acc, val_acc, self.model, epoch)
                best_acc = val_acc
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale > args.patience:
                    print(f"Early stopping at epoch {epoch}!")
                    break

        self.model = load_checkpoint(args.model_save_path, subject_name)
        test_loss, final_acc = self.evaluate()
        print("-" * 50)
        print(
            f"Test_Subject :{subject_name} | Best epoch:{best_epoch} | "
            f"Test Loss:{test_loss:.4f} | Savemodel Acc {final_acc:.4f}"
        )
        print("-" * 50)
        return best_epoch, final_acc


def run_loso_fold(args, test_id, sub_ids, all_data, all_labels):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    test_index = sub_ids.index(test_id)
    fold_data = copy.deepcopy(all_data)
    fold_labels = copy.deepcopy(all_labels)
    test_data = fold_data.pop(test_index)
    test_label = fold_labels.pop(test_index)

    train_data = np.concatenate([align_subject_eeg(sub_d) for sub_d in fold_data], axis=0)
    train_label = np.concatenate(fold_labels, axis=0)
    test_data = align_subject_eeg(test_data)

    train_data = np.expand_dims(train_data, axis=1)
    test_data = np.expand_dims(test_data, axis=1)

    train_dataset = DTUFeatureDataset(
        train_data,
        train_label,
        fs=args.fs,
        lm_name=args.lm_name,
        max_length=args.lm_max_len,
        local_files_only=args.local_files_only,
    )
    test_dataset = DTUFeatureDataset(
        test_data,
        test_label,
        fs=args.fs,
        lm_name=args.lm_name,
        max_length=args.lm_max_len,
        local_files_only=args.local_files_only,
    )

    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, drop_last=True, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, drop_last=False, shuffle=False)
    print(f"train_shape={train_data.shape}, test_shape={test_data.shape}")

    y_tr_flat = train_label.reshape(-1)
    c0 = int((y_tr_flat == 0).sum())
    c1 = int((y_tr_flat == 1).sum())
    class_weights = torch.tensor(
        [(c0 + c1) / (2.0 * max(c0, 1)), (c0 + c1) / (2.0 * max(c1, 1))],
        dtype=torch.float32,
        device=device,
    )

    lm_hidden_size = 384 if 'MiniLM-L6-v2' in args.lm_name else 768
    model = MyNet(
        num_classes=args.class_num,
        chans=args.eeg_channel,
        samples=args.win_len,
        depth=16,
        kernel=8,
        lm_hidden_size=lm_hidden_size,
        embedding_dim=128,
    ).to(device)

    trainer = AADTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epoch=args.max_epoch,
        weight_constraint=LayerWeightNorm(),
        class_weights=class_weights,
        adabn_alpha=args.adabn_alpha,
    )
    return trainer.fit(args, test_id)


if __name__ == '__main__':
    args = argparse.Namespace()
    args.seed = 42
    args.dataset = 'DTU'
    args.subject_number = 18
    args.eeg_channel = 64
    args.trail_number = 60
    args.fs = 128
    args.data_path = "/home/lr30/yangjia/AAD/DATA_preproc/data/"
    args.label_path = "/home/lr30/yangjia/AAD/DATA_preproc/label/"
    args.start_subject = 1
    args.end_subject = args.subject_number

    args.win_time = 2
    args.win_len = math.ceil(args.fs * args.win_time)
    args.overlap = 0.5
    args.window_lap = args.win_len * (1 - args.overlap)

    args.class_num = 2
    args.batch_size = 256
    args.lr = 1e-3
    args.weight_decay = 3e-4
    args.max_epoch = 40
    args.patience = 20

    args.lm_name = 'distilbert-base-uncased'
    args.lm_max_len = 64
    args.local_files_only = True

    args.clip_loss_weight = 0.1
    args.clip_logit_scale = 10.0
    args.adabn_alpha = 0.7 if args.win_time >= 2 else 0.0

    out_root = f"./outputs/{args.dataset}/"
    args.model_save_path = f"{out_root}{args.win_time}s/checkpoints/"
    ensure_dir(args.model_save_path)
    args.log_path = f"{out_root}{args.win_time}s/logs/"
    ensure_dir(args.log_path)

    sub_ids = list(range(1, args.subject_number + 1))
    run_sub_ids = [sid for sid in sub_ids if args.start_subject <= sid <= args.end_subject]
    all_data, all_labels = load_dtu_subjects(args)

    all_accs = []
    for test_id in run_sub_ids:
        print("Test sub_id:", test_id)
        logger = build_logger(test_id, args.log_path, args.win_time)
        best_epoch, test_acc = run_loso_fold(args, test_id, sub_ids, all_data, all_labels)
        all_accs.append(test_acc)
        logger.info(f"{best_epoch}, {test_acc}")

    print(f"DTU {args.win_time}s Mean Acc: {np.mean(all_accs):.4f}% | Std: {np.std(all_accs, ddof=1) if len(all_accs) > 1 else 0.0:.4f}%")
