#!/usr/bin/env python3
"""Add the Hy4.1 DFly2.1 drafter (mtp.safetensors) to a Xylolabs EXL3 model directory.

Xylolabs/Hy4.1-flash-EXL3-4.0bpw ships the DFly configuration in config.json but not the
drafter weights. Honkware/Hy4.1-flash-exl3-4.0bpw ships them as mtp.safetensors.

This script:
  1. links (or copies) mtp.safetensors into the model directory,
  2. adds the drafter's tensor names to model.safetensors.index.json,
  3. checks that config.json describes the DFly drafter.

ExLlamaV3 finds tensors by scanning *.safetensors in the model directory, so step 1 is what
makes the drafter load. Step 2 keeps the index consistent with the files on disk.
config.json and quantization_config.json are not modified.

Usage:
  python3 add_dfly_drafter.py MODEL_DIR DFLY_MTP_SAFETENSORS [--copy]
"""
import argparse
import json
import os
import shutil
import struct
import sys


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("mtp_file")
    ap.add_argument("--copy", action="store_true", help="copy mtp.safetensors instead of symlinking it")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    mtp_src = os.path.abspath(args.mtp_file)
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    config_path = os.path.join(model_dir, "config.json")
    mtp_dst = os.path.join(model_dir, "mtp.safetensors")

    header = read_header(mtp_src)
    bad = [k for k in header if not k.startswith("model.dfly_layers.")]
    if bad:
        sys.exit(f"{mtp_src} has {len(bad)} tensors outside model.dfly_layers, e.g. {bad[:3]}")
    if "model.dfly_layers.final_norm.weight" not in header:
        sys.exit("model.dfly_layers.final_norm.weight is missing; ExLlamaV3 would not enable the drafter")

    cfg = json.load(open(config_path))
    text_cfg = cfg.get("text_config", cfg)
    layers = text_cfg.get("dfly_num_hidden_layers", cfg.get("dfly_num_hidden_layers"))
    if not layers:
        sys.exit("config.json has no dfly_num_hidden_layers; this does not look like a Hy4.1 checkpoint")

    if os.path.lexists(mtp_dst):
        if os.path.realpath(mtp_dst) != os.path.realpath(mtp_src):
            sys.exit(f"{mtp_dst} already exists and points elsewhere; not replacing it")
        print(f"mtp.safetensors already present: {mtp_dst}")
    elif args.copy:
        shutil.copy2(mtp_src, mtp_dst)
        print(f"copied {mtp_src} -> {mtp_dst}")
    else:
        os.symlink(mtp_src, mtp_dst)
        print(f"linked {mtp_dst} -> {mtp_src}")

    index = json.load(open(index_path))
    weight_map = index["weight_map"]
    clash = [k for k in header if k in weight_map and weight_map[k] != "mtp.safetensors"]
    if clash:
        sys.exit(f"{len(clash)} drafter tensors already map to another shard, e.g. {clash[:3]}")
    added = 0
    for k in header:
        if k not in weight_map:
            weight_map[k] = "mtp.safetensors"
            added += 1
    if added:
        backup = index_path + ".orig"
        if not os.path.exists(backup):
            shutil.copy2(index_path, backup)
        tmp = index_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(index, f, indent=2)
            f.write("\n")
        os.replace(tmp, index_path)
    print(f"index: added {added} drafter tensors from mtp.safetensors ({len(header)} in file)")
    print(f"config: dfly_num_hidden_layers={layers}; config.json left unchanged")


if __name__ == "__main__":
    main()
