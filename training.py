import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler, Dataset
import numpy as np
import random

from pathlib import Path

from models import CNN_Classifier
from grapher import createConfusionMatrix

NUM_CLASSES = 4

# Training Settings
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
WEIGHT_DECAY = 0.01

TRAINING_SIZE = 10
VALID_SIZE = 3
TEST_SIZE = 2

SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]

MODE_FOLDER = "Windowed_Data/Raw_Aligned"

RANDOM_SEED = 42


def getSubjects():
    subjects = SUBJECTS
    random.seed(RANDOM_SEED)
    random.shuffle(subjects)
    train = subjects[:TRAINING_SIZE]
    val = subjects[TRAINING_SIZE:TRAINING_SIZE + VALID_SIZE]
    test = subjects[TRAINING_SIZE + VALID_SIZE:
                    TRAINING_SIZE + VALID_SIZE + TEST_SIZE]

    return train, val, test

def printLabelCounts(name, dataset):
    labels = dataset.tensors[1]
    counts = torch.bincount(labels, minlength=NUM_CLASSES)
    print(f"{name} label counts:", counts.tolist())

def getSubjectData(subjects: list[str]):
    data_files = [
        file for file in Path(MODE_FOLDER).iterdir()
        if file.suffix.lower() == ".npy" and file.stem.split("_")[0] in subjects
    ]

    sensor_data = []
    labels = []

    # Read the data files
    for file_path in data_files:
        data = np.load(file_path, allow_pickle=True).item()
        curr_sensor = data['data']
        curr_labels = data['label']

        # Ensure float32
        curr_sensor = curr_sensor.astype(np.float32)

        # Add channel dimension if missing → (N, 1, T)
        if curr_sensor.ndim == 2:
            curr_sensor = np.expand_dims(curr_sensor, axis=1)

        sensor_data.append(curr_sensor)
        labels.append(curr_labels)
        
    sensor_data = np.concatenate(sensor_data, axis=0)
    labels = np.concatenate(labels, axis=0)

    # Convert labels from {1,2,3,4} → {0,1,2,3}
    labels = labels.astype(np.int64) - 1

    sensor_tensor = torch.tensor(sensor_data, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(sensor_tensor, labels_tensor)
    
    return dataset

def f1eval(model: CNN_Classifier, data_loader, criterion, device):

    model.eval()

    total_loss = 0.0
    true_positives = [0, 0, 0, 0]
    true_negatives = [0, 0, 0, 0]
    false_negatives = [0, 0, 0, 0]
    false_positives = [0, 0, 0, 0]
    total_samples = 0
    total_correct = 0

    f1_scores = [0.0, 0.0, 0.0, 0.0]

    confusion = torch.zeros(4, 4, dtype=torch.int64, device=device)

    with torch.no_grad():
        for sensor_batch, labels_batch in data_loader:
            sensor_batch = sensor_batch.to(device)
            labels_batch = labels_batch.to(device)

            outputs = model(sensor_batch)
            loss = criterion(outputs, labels_batch)

            total_loss += loss.item() * labels_batch.size(0)
            predictions = torch.argmax(outputs, dim=1)
            total_samples += labels_batch.size(0)
            total_correct += (predictions == labels_batch).sum().item()

            # Calculate TP TN FP FN for each of the four classes
            for i in range(4):
                true_positives[i] += ((predictions == i) & (labels_batch == i)).sum().item()
                true_negatives[i] += ((predictions != i) & (labels_batch != i)).sum().item()
                false_positives[i] += ((predictions == i) & (labels_batch != i)).sum().item()
                false_negatives[i] += ((predictions != i) & (labels_batch == i)).sum().item()

            for actual, predicted in zip(labels_batch, predictions):
                confusion[actual.item(), predicted.item()] += 1


    prec_arry = [0.0, 0.0, 0.0, 0.0]
    recall_array = [0.0, 0.0, 0.0, 0.0]

    # Calculate F1 for each class
    for i in range(4):

        prec_arry[i] = true_positives[i] / (true_positives[i] + false_positives[i]) if (true_positives[i] + false_positives[i]) > 0 else 0.0
        recall_array[i] = true_positives[i] / (true_positives[i] + false_negatives[i]) if (true_positives[i] + false_negatives[i]) > 0 else 0.0
        f1_scores[i] = (2 * prec_arry[i] * recall_array[i]) / (prec_arry[i] + recall_array[i]) if (prec_arry[i] + recall_array[i]) > 0 else 0.0

    # Unweighted F1 Score
    unweighted_f1 = sum(f1_scores) / 4

    # Weighted F1 Score
    weighted_f1 = 0.0
    for i in range(4):
        support = true_positives[i] + false_negatives[i]
        weighted_f1 += f1_scores[i] * support

    weighted_f1 = weighted_f1 / total_samples
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    class_grids = [prec_arry, recall_array, f1_scores, confusion.cpu().numpy()]

    return avg_loss, avg_acc, unweighted_f1, weighted_f1, class_grids

def trainModel():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_sub, val_sub, test_sub = getSubjects()

    # print("Train subjects:", [p for p in train_sub])
    # print("Val subjects:", [p for p in val_sub])
    # print("Test subjects:", [p for p in test_sub])

    train_set = getSubjectData(train_sub)
    valid_set = getSubjectData(val_sub)
    test_set = getSubjectData(test_sub)

    # printLabelCounts("Train", train_set)
    # printLabelCounts("Validation", valid_set)
    # printLabelCounts("Test", test_set)

    train_labels = train_set.tensors[1]

    counts = np.bincount(train_labels)
    weights = counts.sum() / np.maximum(counts, 1) 
    weights = weights / weights.mean()

    label_class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    # print(label_class_weights)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    # train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    model = CNN_Classifier().to(device)

    loss_func = nn.CrossEntropyLoss(weight=label_class_weights, label_smoothing=0.1)
    # loss_func = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Learning Rate Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)

    print("Data loaded, starting Model Training")

    # Have early stopping if f1 doesn't improve within 15 epochs
    best_f1 = 0.0
    patience = 15
    counter = 0

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        num_corr = 0
        total_samples = 0
        for sensor_batch, labels_batch in train_loader:
            sensor_batch = sensor_batch.to(device)
            labels_batch = labels_batch.to(device)

            opt.zero_grad()

            outputs = model(sensor_batch)
            loss = loss_func(outputs, labels_batch)

            loss.backward()
            opt.step()

            total_loss += loss.item() * labels_batch.size(0)
            predictions = torch.argmax(outputs, dim=1)
            num_corr += (predictions == labels_batch).sum().item()
            total_samples += labels_batch.size(0)

        train_loss = total_loss / total_samples
        train_acc = num_corr / total_samples
        val_loss, val_acc, val_un_f1, val_w_f1, _ = f1eval(model, val_loader, loss_func, device)

        # Focus on maximizing the macro F1 Score
        scheduler.step(val_un_f1)
        
        print(
            f"Epoch {epoch + 1:2d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val UN-F1: {val_un_f1:.4f} | "
            f"Val W-F1: {val_w_f1:.4f}"
        )

        if val_un_f1 > best_f1:
            best_f1 = val_un_f1
            counter = 0
            print("***Saving best current model***")
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1

        if counter >= patience:            
            # Load the best model before we evaluate
            model.load_state_dict(torch.load("best_model.pth", map_location=device))
            break

    test_loss, test_accuracy, test_un_f1, test_w_f1, grids = f1eval(model, test_loader, loss_func, device)

    print("\nFinal Test Performance")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Unweighted F1 Score: {test_un_f1:.4f}")
    print(f"Weighted F1 Score: {test_w_f1:.4f}")


    # Create confusion matrix
    createConfusionMatrix(grids[3])

    # precision = tp / tp + fp
    # recall = tp / tp + fn
    # f1 = 2 * p * r / p + r
    baseline_p = grids[0][0]
    baseline_r = grids[1][0]
    stress_p = grids[0][1]
    stress_r = grids[1][1]
    amusement_p = grids[0][2]
    amusement_r = grids[1][2]
    meditation_p = grids[0][3]
    mediation_r = grids[1][3]

    baseline_f = grids[2][0]
    stress_f = grids[2][1]
    amusement_f = grids[2][2]
    meditation_f = grids[2][3]

    print(" Class      | Precision | Recall  | F-1 Score")
    print("--------------------------------------------")
    print(f" Baseline   | {baseline_p:.4f}    | {baseline_r:.4f}  | {baseline_f:.4f}")
    print(f" Stress     | {stress_p:.4f}    | {stress_r:.4f}  | {stress_f:.4f}")
    print(f" Amusement  | {amusement_p:.4f}    | {amusement_r:.4f}  | {amusement_f:.4f}")
    print(f" Meditation | {meditation_p:.4f}    | {mediation_r:.4f}  | {meditation_f:.4f}")



if __name__ == "__main__":
    trainModel()