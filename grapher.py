import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


def graphSubject(file: str):
    
    df = pd.read_csv(file)

    subject_number = int(Path(file).stem.split("_")[0][1:])
    emotion = Path(file).stem.split("_")[1]
    title = f"Subject {subject_number}: {emotion}"

    filtered = file.split("/")[1] == "BWBP_Filtered"

    if filtered:
        title += " (Filtered)"

    subsect = df.loc[0:2000, 'BVP']
    plt.figure(figsize=(16,6))
    plt.plot(subsect)
    plt.xlabel("Time (64Hz)")
    plt.ylabel("BVP")
    plt.title(title)

    if filtered:
        output = f"Images/Filtered_{emotion}_S{subject_number}.png"
    else:
        output = f"Images/Raw_{emotion}_S{subject_number}.png"

    plt.savefig(output, bbox_inches='tight', pad_inches=0.25)


def graphSubjectAll(subjectNum: int):
    graphSubject(f"Segmented_Labels/BWBP_Filtered/S{subjectNum}_Meditation-1.csv")
    graphSubject(f"Segmented_Labels/BWBP_Filtered/S{subjectNum}_Meditation-2.csv")
    graphSubject(f"Segmented_Labels/BWBP_Filtered/S{subjectNum}_Baseline-1.csv")
    graphSubject(f"Segmented_Labels/BWBP_Filtered/S{subjectNum}_Stress-1.csv")
    graphSubject(f"Segmented_Labels/BWBP_Filtered/S{subjectNum}_Amusement-1.csv")

    graphSubject(f"Segmented_Labels/Raw_Aligned/S{subjectNum}_Meditation-1.csv")
    graphSubject(f"Segmented_Labels/Raw_Aligned/S{subjectNum}_Meditation-2.csv")
    graphSubject(f"Segmented_Labels/Raw_Aligned/S{subjectNum}_Baseline-1.csv")
    graphSubject(f"Segmented_Labels/Raw_Aligned/S{subjectNum}_Stress-1.csv")
    graphSubject(f"Segmented_Labels/Raw_Aligned/S{subjectNum}_Amusement-1.csv")


def createConfusionMatrix(data: np.ndarray):

    classes = ["Baseline", "Stress", "Amusement", "Meditation"]

    fig, ax = plt.subplots()

    im = ax.imshow(data, cmap="Blues")

    # Axis ticks and labels
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    # Axis titles
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    # Rotate x labels for readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate each cell
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(data[i, j]),
                    ha="center", va="center")

    # Add colorbar
    fig.colorbar(im)

    plt.tight_layout()
    plt.savefig("confusion_matrix.png")

if __name__ == "__main__":
    graphSubjectAll(10)


# if __name__ == "__main__":
#     file = "BWBP_Filtered/S10.csv"

#     df = pd.read_csv(file)
#     subsect = df.loc[2000:10000, 'BVP']

#     # Set global font size scaling
#     plt.rcParams.update({
#         'font.size': 18,          # base font size
#         'axes.titlesize': 32,     # title
#         'axes.labelsize': 24,     # axis labels
#         'xtick.labelsize': 20,    # x tick labels
#         'ytick.labelsize': 20,    # y tick labels
#         'legend.fontsize': 24
#     })

#     plt.figure(figsize=(12, 6))  # larger figure for readability
#     plt.plot(subsect)

#     plt.xlabel("Time (64Hz)")
#     plt.ylabel("BVP")
#     plt.title("Subject 10: After Filter")

#     plt.tight_layout()
#     plt.show()