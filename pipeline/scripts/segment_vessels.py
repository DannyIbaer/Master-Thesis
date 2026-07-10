import os

root = "E:/Daniel_data"

for folder in os.listdir(root):
    path = os.path.join(root, folder)

    if os.path.isdir(path):
        for fname in ["func_mask.npy", "snr_map.npy", "struct_mask.npy","bfi_map.npy"]:
            fpath = os.path.join(path, fname)
            if os.path.exists(fpath):
                os.remove(fpath)
                print("Deleted:", fpath)