#!/usr/bin/env python3
"""tools/aot-check/sysroot.py RID DEST_DIR  ->  prints the sysroot folder (DEST_DIR/<arch>)

Fetches the Linux sysroot that .NET itself is built against (Ubuntu 18.04, glibc 2.27) for a NativeAOT publish with
`-p:SysRoot=<folder> -p:LinkerFlavor=lld` (publish.sh: AOT_SYSROOT), so the library runs on older distributions than the build
machine (docs/c-api.md "Distribution", #697). The sysroot is the `/crossrootfs/<arch>` layer of the .NET cross-build image
mcr.microsoft.com/dotnet-buildtools/prereqs:<AOT_SYSROOT_IMAGE>-cross-<amd64|arm64>, downloaded from the registry without Docker
(only that layer, ~240 MB) and made relocatable (its absolute symlinks become relative). The compiler and linker are the build
machine's own clang and lld; the sysroot only supplies the C library, its headers and the startup files.

A folder that already holds the sysroot of the same image digest is reused. Standard library only (run it with python3 -I).
"""
import json
import os
import shutil
import sys
import tarfile
import urllib.request

REGISTRY = "https://mcr.microsoft.com/v2/dotnet-buildtools/prereqs"
IMAGE = os.environ.get("AOT_SYSROOT_IMAGE", "azurelinux-3.0-net11.0")
ARCHES = {"linux-x64": ("amd64", "x64"), "linux-arm64": ("arm64", "arm64")}
ACCEPT = ", ".join([
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.index.v1+json",
])


def fetch(url, accept=None):
    request = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
    return urllib.request.urlopen(request, timeout=120)


def fetch_json(url, accept=None):
    with fetch(url, accept) as response:
        return json.load(response)


def manifest(tag):
    """The image manifest of the build machine's platform (the cross images are amd64 images; the sysroot is the same in all)."""
    document = fetch_json(f"{REGISTRY}/manifests/{tag}", ACCEPT)
    if "manifests" in document:  # an index: take linux/amd64, whose /crossrootfs is the one the image builds with
        entry = next(m for m in document["manifests"]
                     if m.get("platform", {}).get("os") == "linux" and m.get("platform", {}).get("architecture") == "amd64")
        document = fetch_json(f"{REGISTRY}/manifests/{entry['digest']}", ACCEPT)
    return document


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ARCHES:
        sys.exit(f"usage: sysroot.py {{{'|'.join(ARCHES)}}} DEST_DIR")
    image_arch, root_arch = ARCHES[sys.argv[1]]
    dest = os.path.abspath(sys.argv[2])
    root = os.path.join(dest, root_arch)
    tag = f"{IMAGE}-cross-{image_arch}"

    image = manifest(tag)
    config = fetch_json(f"{REGISTRY}/blobs/{image['config']['digest']}")
    # History entries without empty_layer map one to one onto the layers; the sysroot is the one that copies /crossrootfs/<arch>.
    steps = [h.get("created_by", "") for h in config["history"] if not h.get("empty_layer")]
    if len(steps) != len(image["layers"]):
        sys.exit(f"sysroot: {tag} has {len(steps)} layer steps for {len(image['layers'])} layers")
    prefix = f"/crossrootfs/{root_arch}"
    matches = [layer for step, layer in zip(steps, image["layers"]) if "COPY" in step and f"{prefix} " in step + " "]
    if len(matches) != 1:
        sys.exit(f"sysroot: {tag} has {len(matches)} layers that copy {prefix}")
    layer = matches[0]

    stamp = os.path.join(dest, f".{root_arch}.digest")
    if os.path.isdir(root) and os.path.isfile(stamp) and open(stamp).read().strip() == layer["digest"]:
        print(f"sysroot: {root} is {tag} ({layer['digest']}), already there", file=sys.stderr)
        print(root)
        return

    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    print(f"sysroot: {tag} layer {layer['digest']} ({layer['size'] // (1 << 20)} MiB) -> {root}", file=sys.stderr)
    member_prefix = prefix.lstrip("/") + "/"

    def relocate(member, path):
        name = member.name.lstrip("./").lstrip("/")
        if not name.startswith(member_prefix):
            return None  # only the sysroot
        member = member.replace(name=root_arch + "/" + name[len(member_prefix):], deep=False)
        if member.issym() and member.linkname.startswith(prefix + "/"):
            # /crossrootfs/x64/usr/lib -> relative to the link's own folder, so the folder can live anywhere.
            target = member.linkname[len(prefix) + 1:]
            link_dir = os.path.dirname(member.name[len(root_arch) + 1:])
            member = member.replace(linkname=os.path.relpath(target, link_dir or "."), deep=False)
        elif member.islnk():
            if not member.linkname.lstrip("./").lstrip("/").startswith(member_prefix):
                return None
            member = member.replace(linkname=root_arch + "/" + member.linkname.lstrip("./").lstrip("/")[len(member_prefix):],
                                    deep=False)
        if member.isdev():
            return None  # /dev nodes: not needed to link, and not creatable without root
        return tarfile.tar_filter(member, path) if hasattr(tarfile, "tar_filter") else member

    with fetch(f"{REGISTRY}/blobs/{layer['digest']}") as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            archive.extractall(dest, filter=relocate)
    if not os.path.isfile(os.path.join(root, "usr/include/stdio.h")):
        sys.exit(f"sysroot: {root} has no usr/include/stdio.h")
    with open(stamp, "w") as file:
        file.write(layer["digest"] + "\n")
    print(root)


if __name__ == "__main__":
    main()
