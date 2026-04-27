import scipy.signal as scipy
import pandas as pd
import numpy as np
import os

from pathlib import Path

# Butterworth Bandpass Filter Settings
#   Low Cutoff: 0.5Hz (Removes Baseline Wander)
#   High Cutoff: 4Hz (Removes High-Frequency noise, 4Hz ~ 240BPM)
#   Order: 4th (Balance between sharpness and phase distortion)
LOW_CUTOFF = 0.5
HIGH_CUTOFF = 4
ORDER = 4
SAMPLING_FREQUENCY = 64

# Window Settings
WINDOW_SIZE = 30        # Seconds
STEP_SIZE = 0.166667    # % of Window_Size

# Load a npy file as a dataframe to avoid any major changes
def loadNpyAsDataFrame(file_path: Path) -> pd.DataFrame:

    data = np.load(file_path, allow_pickle=True)

    if isinstance(data, np.ndarray) and data.shape == ():
        data = data.item()

        if isinstance(data, dict):
            return pd.DataFrame(data)

    if isinstance(data, np.ndarray) and data.ndim == 2:
        return pd.DataFrame({
            "BVP": data[:, 0],
            "label": data[:, 1]
        })

# Saves dataframe to npy file to avoid major logic changes
def saveDataFrameAsNpy(df: pd.DataFrame, output_path: Path):
    np.save(output_path, {
        "BVP": df["BVP"].to_numpy(),
        "label": df["label"].to_numpy()
    })


def applyButterworthBandpass(df: pd.DataFrame):
    filter = scipy.butter(N=ORDER, Wn=[LOW_CUTOFF, HIGH_CUTOFF], output="sos", fs=SAMPLING_FREQUENCY, btype='bandpass')

    filtered_bvp_data = scipy.sosfiltfilt(filter, df["BVP"])

    df["BVP"] = filtered_bvp_data

    return df


def addFilterToDataset(input_folder: Path):
    files = [file for file in input_folder.iterdir() if file.suffix.lower() == ".npy"]

    output_folder = Path("BWBP_Filtered")
    os.makedirs(output_folder, exist_ok=True)

    for file in files:
        print(f"Applying filter to {file.stem}")

        data = loadNpyAsDataFrame(file)
        data = applyButterworthBandpass(data)

        saveDataFrameAsNpy(data, output_folder / f"{file.stem}.npy")


# Separate data into segments where each segment has a single label
def dataLabelSegmentation(input_folder: Path):
    label_vals = [{"label": "Baseline",   "length": []},
                  {"label": "Stress",     "length": []},
                  {"label": "Amusement",  "length": []},
                  {"label": "Meditation", "length": []}]
    valid_labels = {1, 2, 3, 4}

    files = [file for file in input_folder.iterdir() if file.suffix.lower() == ".npy"]

    output_folder = Path(f"Segmented_Labels/{input_folder.name}")
    os.makedirs(output_folder, exist_ok=True)
    
    for file_path in files:
        label_index = [1, 1, 1, 1]

        print(f"Processing file: {file_path.stem}")

        df = loadNpyAsDataFrame(file_path)

        # Create segment ids for each unique segment
        df["seg_id"] = (df["label"] != df["label"].shift()).cumsum()
        segments = [seg_df for _, seg_df in df.groupby("seg_id")]

        for segment in segments:
            label = int(segment["label"].iloc[0])

            # If the label isn't 1 - 4, skip
            if label not in valid_labels:
                continue

            segment = segment.drop(columns=["seg_id"])

            label_name = label_vals[label - 1]["label"]
            index = label_index[label - 1]

            output_path = output_folder / f"{file_path.stem}_{label_name}-{index}.npy"
            saveDataFrameAsNpy(segment, output_path)

            # Increment the label index and add the segment length to the list
            label_index[label - 1] += 1
            label_vals[label - 1]["length"].append({
                "filename": f"{file_path.stem}_{label_name}-{index}.npy",
                "segment_length": len(segment)
            })


def convertFileToWindows(df: pd.DataFrame, windowSize: int, stride: int):
    windows = []
    labels = []

    bvp = df["BVP"].to_numpy()
    label = df["label"].to_numpy()

    for start in range(0, len(bvp) - windowSize + 1, stride):
        end = start + windowSize

        bvp_window = bvp[start:end].astype(np.float32)
        label_window = label[start:end]

        # Window normalization
        bvp_window = (bvp_window - np.mean(bvp_window)) / np.std(bvp_window)

        windows.append(bvp_window)
        labels.append(label_window[0])

    return {
        "data": np.array(windows),
        "label": np.array(labels)
    }


def createWindowsForData(input_folder: Path):
    output_folder = Path(f"Windowed_Data/{input_folder.name}")
    os.makedirs(output_folder, exist_ok=True)

    files = [file for file in input_folder.iterdir() if file.suffix.lower() == ".npy"]

    windowSize = WINDOW_SIZE * SAMPLING_FREQUENCY
    stride = int(windowSize * STEP_SIZE)

    for file_path in files:
        print(f"Creating windows for: {input_folder.name}/{file_path.stem}")

        df = loadNpyAsDataFrame(file_path)

        # Convert the data into windows, then save the new file
        windowedData = convertFileToWindows(df, windowSize, stride)

        np.save(output_folder / f"{file_path.stem}.npy", windowedData)


if __name__ == "__main__":
    path = Path("Raw_Aligned/")
    addFilterToDataset(path)

    dataLabelSegmentation(path)

    path = Path("BWBP_Filtered/")
    dataLabelSegmentation(path)

    path = Path("Segmented_Labels/BWBP_Filtered")
    createWindowsForData(path)

    path = Path("Segmented_Labels/Raw_Aligned")
    createWindowsForData(path)