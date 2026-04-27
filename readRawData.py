import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
import os

# Sample rates are in Hz (Samples per second)
SAMPLE_RATES = {
    "Chest": 700,
    "Wrist_ACC": 32,
    "Wrist_BVP": 64,
    "Wrist_EDA": 4,
    "Wrist_Temp": 4,
    "Labels": 700
}

def unpackPKL(filepath):

    with open(filepath, "rb") as file:
        file_data = pickle.load(file, encoding="latin1")
        return file_data

def getSynchronizedData(dir_path: Path):

    sub_folders = [path for path in dir_path.iterdir() if path.is_dir()]

    synch_data = []

    for sub in sub_folders:
        data_files = [path for path in sub.iterdir() if path.is_file() and path.suffix.lower() == ".pkl"]

        for file in data_files:
            data = unpackPKL(file)
            synch_data.append({
                "file": file.stem,
                "data": data
            })

    return synch_data

def write_to_hdf5(h5_group, key, value):
    if isinstance(value, dict):
        sub_group = h5_group.create_group(key)
        for sub_key, sub_value in value.items():
            write_to_hdf5(sub_group, sub_key, sub_value)
    else:
        try:
            arr = np.asarray(value)
            h5_group.create_dataset(key, data=arr)
        except TypeError:
            h5_group.attrs[key] = str(value)


def alignData():
    synch_data = getSynchronizedData(Path("WESAD"))

    print(len(synch_data))

    os.makedirs("Raw_Aligned/", exist_ok=True)

    # Contains all the aligned BVP data with the labels
    alignedData = []
    modifier = SAMPLE_RATES["Labels"] / SAMPLE_RATES["Wrist_BVP"]
    
    # Downsample the labels to be in synch with the Wrist BVP sensor data
    for subject in synch_data:
        print(f"Now aligning: {subject['file']}")
        subject_data = subject["data"]
        labels = subject_data["label"]
        wrist_bvp = subject_data["signal"]["wrist"]["BVP"]

        labels = np.asarray(labels).flatten()
        wrist_bvp = np.asarray(wrist_bvp).flatten()
        
        # Downsample the labels to align with the BVP sensor data
        aligned_labels = []
        for i in range(len(wrist_bvp)):
            
            start_idx = int(i * modifier)
            end_idx = int((i + 1) * modifier)

            if start_idx >= len(labels):
                break
            end_idx = min(end_idx, len(labels))
            window = labels[start_idx:end_idx]

            if len(window) == 0:
                aligned_label = labels[min(start_idx, len(labels) - 1)]
            else:
                aligned_label = Counter(window).most_common(1)[0][0]

            aligned_labels.append(aligned_label)
    
        
        subject_data = {
            "BVP": wrist_bvp,
            "label": aligned_labels
        }
        sub_df = pd.DataFrame(subject_data)
        np.save(f"Raw_Aligned/{subject['file']}", sub_df)
        
        for bvp, label in zip(wrist_bvp, aligned_labels):
            alignedData.append({
                "subject": subject["file"],
                "BVP": bvp,
                "label": label
            })

if __name__ == "__main__":
    alignData()