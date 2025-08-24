import os
import shutil

# Original structured path
base_path = "chest_dataset"
splits = ["train", "val", "test"]
infected_labels = ["ASD", "VSD", "PDA"]

for split in splits:
    src_dir = os.path.join(base_path, split)

    # Create infected folder if not exists
    infected_dir = os.path.join(src_dir, "infected")
    os.makedirs(infected_dir, exist_ok=True)

    for label in infected_labels:
        label_path = os.path.join(src_dir, label)
        if os.path.exists(label_path):
            for fname in os.listdir(label_path):
                src_file = os.path.join(label_path, fname)
                dst_file = os.path.join(infected_dir, fname)
                shutil.move(src_file, dst_file)
            os.rmdir(label_path)  # remove empty folder
            print(f"✅ Moved {label} → infected in {split}/")

print("✅ Dataset successfully restructured into 'normal' and 'infected'.")
