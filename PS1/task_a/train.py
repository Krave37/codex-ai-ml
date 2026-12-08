import os
import sys
import csv
import time
import torch
import torch.nn as Neu
from loader import get_loaders
from Cnn import Cnn
from Resnet import make_resnet
from batch_run import run_batch

Results_path = "/home/krave37/ml-projects/codex-ai-ml/PS1/task_a/results/"


def train(name, epochs):
    torch.manual_seed(0)

    if name == "cnn":
        size = 128
        learning_rate = 1e-3
        model = Cnn()
    else:
        size = 224
        learning_rate = 1e-4
        model = make_resnet()
    model = model.to("cuda")

    dataloader_train, dataloader_val, dataloader_test = get_loaders(size)
    loss_fn = Neu.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

    folder = Results_path + name + "/"
    os.makedirs(folder, exist_ok = True)
    history_path = folder + "history.csv"
    best_path = folder + "best.pt"

    history_file = open(history_path, "w", newline = "")
    writer = csv.writer(history_file)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])
    history_file.close()

    best_val_acc = -1.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = run_batch(model, dataloader_train, loss_fn, optimizer)
        val_loss, val_acc = run_batch(model, dataloader_val, loss_fn)
        seconds = time.time() - start

        row = [epoch, round(train_loss, 4), round(train_acc, 4), round(val_loss, 4), round(val_acc, 4), round(seconds)]
        history_file = open(history_path, "a", newline = "")
        writer = csv.writer(history_file)
        writer.writerow(row)
        history_file.close()

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            saved = "  saved"

        print(name, "epoch", epoch,
              " train loss", round(train_loss, 3), "acc", round(train_acc, 3),
              " val loss", round(val_loss, 3), "acc", round(val_acc, 3),
              " ", round(seconds), "s" + saved)


if __name__ == "__main__":
    name = sys.argv[1]
    epochs = int(sys.argv[2])
    train(name, epochs)
