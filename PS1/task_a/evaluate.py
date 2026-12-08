import os
import sys
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from loader import get_loaders, Data_path
from Cnn import Cnn
from Resnet import make_resnet

Results_path = "/home/krave37/ml-projects/codex-ai-ml/PS1/task_a/results/"


def evaluate(name):
    folder = Results_path + name + "/"

    if name == "cnn":
        size = 128
        model = Cnn()
    else:
        size = 224
        model = make_resnet()
    weights = torch.load(folder + "best.pt", map_location = "cuda")
    model.load_state_dict(weights)
    model = model.to("cuda")
    model.eval()

    dataloader_train, dataloader_val, dataloader_test = get_loaders(size)

    all_probs = []
    all_labels = []
    with torch.no_grad():
        for x, y in dataloader_test:
            x = x.to("cuda")
            logits = model(x)
            probs = torch.sigmoid(logits)
            probs = probs.squeeze(1)
            probs = probs.cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = np.zeros(len(probs), dtype = int)
    preds[probs > 0.5] = 1

    test_subset = dataloader_test.dataset
    full_dataset = test_subset.dataset
    test_indices = test_subset.indices

    predictions_file = open(folder + "predictions.csv", "w", newline = "")
    writer = csv.writer(predictions_file)
    writer.writerow(["file", "label", "prob_dog", "pred"])
    for k in range(len(probs)):
        image_number = test_indices[k]
        path, label_from_folder = full_dataset.samples[image_number]
        short_path = os.path.relpath(path, Data_path)
        writer.writerow([short_path, labels[k], round(float(probs[k]), 4), preds[k]])
    predictions_file.close()

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division = 0)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)

    metrics_file = open(folder + "metrics.txt", "w")
    metrics_file.write("accuracy: " + str(round(accuracy, 4)) + "\n")
    metrics_file.write("precision: " + str(round(precision, 4)) + "\n")
    metrics_file.write("recall: " + str(round(recall, 4)) + "\n")
    metrics_file.write("f1: " + str(round(f1, 4)) + "\n")
    metrics_file.close()
    print(name, "test: accuracy", round(accuracy, 4), " precision", round(precision, 4),
          " recall", round(recall, 4), " f1", round(f1, 4))

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize = (4, 4))
    ax.imshow(cm, cmap = "Blues")
    biggest = cm.max()
    for row in range(2):
        for col in range(2):
            count = cm[row][col]
            if count > biggest / 2:
                text_colour = "white"
            else:
                text_colour = "black"
            ax.text(col, row, str(count), ha = "center", va = "center", color = text_colour, fontsize = 14)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["cat", "dog"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["cat", "dog"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(name + ": test confusion matrix")
    fig.tight_layout()
    fig.savefig(folder + "confusion.png", dpi = 150)
    plt.close(fig)

    epochs = []
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    history_file = open(folder + "history.csv", newline = "")
    reader = csv.reader(history_file)
    header = next(reader)
    for row in reader:
        epochs.append(int(row[0]))
        train_losses.append(float(row[1]))
        train_accs.append(float(row[2]))
        val_losses.append(float(row[3]))
        val_accs.append(float(row[4]))
    history_file.close()

    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize = (9, 3.5))
    loss_ax.plot(epochs, train_losses, "o-", label = "train")
    loss_ax.plot(epochs, val_losses, "o-", label = "val")
    loss_ax.set_title("loss")
    loss_ax.set_xlabel("epoch")
    loss_ax.legend()
    acc_ax.plot(epochs, train_accs, "o-", label = "train")
    acc_ax.plot(epochs, val_accs, "o-", label = "val")
    acc_ax.set_title("accuracy")
    acc_ax.set_xlabel("epoch")
    acc_ax.legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(folder + "curves.png", dpi = 150)
    plt.close(fig)


if __name__ == "__main__":
    name = sys.argv[1]
    evaluate(name)
