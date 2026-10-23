
import h5py

with h5py.File("data/demo_data.h5", "r") as f:
    print(list(f.keys()))

    for group in f:
        print(f"\n{group}:")
        print(list(f[group].keys()))

with h5py.File("data/demo_data.h5", "r") as f:

    print("ECG shape:", f["signals/ecgs"].shape)
    print("Sampling rate:", f.attrs["sampling_rate_hz"])

    print("\nECG metadata:")
    for i in range(len(f["metadata/ecg_id"])):
        print(
            "ID:", f["metadata/ecg_id"][i],
            "| Split:", f["metadata/split"].asstr()[i],
            "| Age:", f["metadata/age"][i],
            "| Sex:", f["metadata/sex"][i],
            "| Diagnosis:", f["metadata/superclasses"].asstr()[i]
        )

