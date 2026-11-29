"""Generates the JPEG 2000 decoder fixtures in tests/Sharplight.ImageCodecs.Tests/Fixtures/jpeg2000/.

Each case is <name>.jp2 or <name>.j2k plus <name>.png, which holds Pillow's decode of it
(Image.open(f).convert("RGB"), or convert("L") for gray images). Most cases are encoded with Pillow's own
JPEG 2000 encoder; options Pillow does not expose (code-block styles, POC, SOP/EPH, tile-parts, ROI, component
subsampling, precisions other than 8 bits, signed samples) are encoded by calling the OpenJPEG library bundled
with Pillow (pillow.libs/libopenjp2-*.so) through ctypes. The ONNX conformance image is copied from --onnx.

Run with a Pillow (OpenJPEG 2.5.4) venv:
    python -I tools/gen-jpeg2000-tests.py [--onnx /tmp/jpeg2k.bin] [--raw-dir DIR]
--raw-dir additionally writes the expected pixels as raw bytes plus a manifest.txt (name file raw width height channels).
"""

import argparse
import ctypes
import glob
import io
import os
import shutil

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(REPO, "tests", "Sharplight.ImageCodecs.Tests", "Fixtures", "jpeg2000")

CHANNELS = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4}


def synthetic(width, height, channels, seed, maximum=255):
    """Gradients plus noise, one plane per channel, values in [0, maximum]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    planes = []
    for c in range(channels):
        wave = np.sin((xx * (c + 1) + yy * 2) / 5.0) * 0.25 + 0.5
        ramp = (xx / max(width - 1, 1)) * (0.4 if c % 2 else 0.6) + (yy / max(height - 1, 1)) * 0.3
        value = (wave * 0.5 + ramp * 0.5) * maximum + rng.normal(0, maximum * 0.04, (height, width))
        planes.append(np.clip(np.round(value), 0, maximum))
    return np.stack(planes, -1).astype(np.int64)


def pillow_image(width, height, mode, seed):
    array = synthetic(width, height, CHANNELS[mode], seed).astype(np.uint8)
    return Image.fromarray(array[..., 0] if mode == "L" else array, mode)


# --- OpenJPEG through ctypes -------------------------------------------------------------------------------------

class OpjPoc(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("resno0", "compno0", "layno1", "resno1", "compno1", "layno0", "precno0", "precno1")] + [
        ("prg1", ctypes.c_int), ("prg", ctypes.c_int), ("progorder", ctypes.c_char * 5), ("tile", ctypes.c_uint32),
        ("tx0", ctypes.c_int32), ("tx1", ctypes.c_int32), ("ty0", ctypes.c_int32), ("ty1", ctypes.c_int32)] + [
        (n, ctypes.c_uint32) for n in ("layS", "resS", "compS", "prcS", "layE", "resE", "compE", "prcE",
                                        "txS", "txE", "tyS", "tyE", "dx", "dy",
                                        "lay_t", "res_t", "comp_t", "prc_t", "tx0_t", "ty0_t")]


PATH_LEN = 4096
MAX_RESOLUTIONS = 33
JPWL_SPECS = 16


class OpjCParameters(ctypes.Structure):
    _fields_ = [
        ("tile_size_on", ctypes.c_int), ("cp_tx0", ctypes.c_int), ("cp_ty0", ctypes.c_int), ("cp_tdx", ctypes.c_int),
        ("cp_tdy", ctypes.c_int), ("cp_disto_alloc", ctypes.c_int), ("cp_fixed_alloc", ctypes.c_int),
        ("cp_fixed_quality", ctypes.c_int), ("cp_matrice", ctypes.c_void_p), ("cp_comment", ctypes.c_char_p),
        ("csty", ctypes.c_int), ("prog_order", ctypes.c_int), ("POC", OpjPoc * 32), ("numpocs", ctypes.c_uint32),
        ("tcp_numlayers", ctypes.c_int), ("tcp_rates", ctypes.c_float * 100), ("tcp_distoratio", ctypes.c_float * 100),
        ("numresolution", ctypes.c_int), ("cblockw_init", ctypes.c_int), ("cblockh_init", ctypes.c_int), ("mode", ctypes.c_int),
        ("irreversible", ctypes.c_int), ("roi_compno", ctypes.c_int), ("roi_shift", ctypes.c_int), ("res_spec", ctypes.c_int),
        ("prcw_init", ctypes.c_int * MAX_RESOLUTIONS), ("prch_init", ctypes.c_int * MAX_RESOLUTIONS),
        ("infile", ctypes.c_char * PATH_LEN), ("outfile", ctypes.c_char * PATH_LEN), ("index_on", ctypes.c_int),
        ("index", ctypes.c_char * PATH_LEN), ("image_offset_x0", ctypes.c_int), ("image_offset_y0", ctypes.c_int),
        ("subsampling_dx", ctypes.c_int), ("subsampling_dy", ctypes.c_int), ("decod_format", ctypes.c_int),
        ("cod_format", ctypes.c_int), ("jpwl_epc_on", ctypes.c_int), ("jpwl_hprot_MH", ctypes.c_int),
        ("jpwl_hprot_TPH_tileno", ctypes.c_int * JPWL_SPECS), ("jpwl_hprot_TPH", ctypes.c_int * JPWL_SPECS),
        ("jpwl_pprot_tileno", ctypes.c_int * JPWL_SPECS), ("jpwl_pprot_packno", ctypes.c_int * JPWL_SPECS),
        ("jpwl_pprot", ctypes.c_int * JPWL_SPECS), ("jpwl_sens_size", ctypes.c_int), ("jpwl_sens_addr", ctypes.c_int),
        ("jpwl_sens_range", ctypes.c_int), ("jpwl_sens_MH", ctypes.c_int), ("jpwl_sens_TPH_tileno", ctypes.c_int * JPWL_SPECS),
        ("jpwl_sens_TPH", ctypes.c_int * JPWL_SPECS), ("cp_cinema", ctypes.c_int), ("max_comp_size", ctypes.c_int),
        ("cp_rsiz", ctypes.c_int), ("tp_on", ctypes.c_char), ("tp_flag", ctypes.c_char), ("tcp_mct", ctypes.c_char),
        ("jpip_on", ctypes.c_int), ("mct_data", ctypes.c_void_p), ("max_cs_size", ctypes.c_int), ("rsiz", ctypes.c_uint16),
    ]


class OpjComponentParameters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("dx", "dy", "w", "h", "x0", "y0", "prec", "bpp", "sgnd")]


class OpjComponent(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("dx", "dy", "w", "h", "x0", "y0", "prec", "bpp", "sgnd", "resno_decoded", "factor")] + [
        ("data", ctypes.POINTER(ctypes.c_int32)), ("alpha", ctypes.c_uint16)]


class OpjImage(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("x0", "y0", "x1", "y1", "numcomps")] + [
        ("color_space", ctypes.c_int), ("comps", ctypes.POINTER(OpjComponent)), ("icc_profile_buf", ctypes.c_void_p),
        ("icc_profile_len", ctypes.c_uint32)]


@ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
def OPJ_ERROR_HANDLER(message, _):
    print("OpenJPEG:", message.decode().strip())


def load_openjpeg():
    import PIL
    pattern = os.path.join(os.path.dirname(os.path.dirname(PIL.__file__)), "pillow.libs", "libopenjp2*.so*")
    library = ctypes.CDLL(sorted(glob.glob(pattern))[0])
    library.opj_image_create.restype = ctypes.POINTER(OpjImage)
    library.opj_image_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(OpjComponentParameters), ctypes.c_int]
    library.opj_create_compress.restype = ctypes.c_void_p
    library.opj_setup_encoder.argtypes = [ctypes.c_void_p, ctypes.POINTER(OpjCParameters), ctypes.POINTER(OpjImage)]
    library.opj_stream_create_default_file_stream.restype = ctypes.c_void_p
    library.opj_stream_create_default_file_stream.argtypes = [ctypes.c_char_p, ctypes.c_int]
    for name in ("opj_start_compress",):
        getattr(library, name).argtypes = [ctypes.c_void_p, ctypes.POINTER(OpjImage), ctypes.c_void_p]
    for name in ("opj_encode", "opj_end_compress"):
        getattr(library, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.opj_stream_destroy.argtypes = [ctypes.c_void_p]
    library.opj_destroy_codec.argtypes = [ctypes.c_void_p]
    library.opj_image_destroy.argtypes = [ctypes.POINTER(OpjImage)]
    library.opj_set_default_encoder_parameters.argtypes = [ctypes.POINTER(OpjCParameters)]
    check = OpjCParameters()
    library.opj_set_default_encoder_parameters(ctypes.byref(check))
    layout_ok = (check.numresolution == 6 and check.cblockw_init == 64 and check.roi_compno == -1
                 and check.subsampling_dx == 1 and check.decod_format == -1 and check.cod_format == -1)
    if not layout_ok:
        raise RuntimeError("opj_cparameters_t layout does not match this OpenJPEG build")
    return library


PROGRESSIONS = {"LRCP": 0, "RLCP": 1, "RPCL": 2, "PCRL": 3, "CPRL": 4}
COLOR_SPACES = {"srgb": 1, "gray": 2, "unspecified": 0}


def opj_encode(library, path, planes, precision=8, signed=False, subsampling=None, offset=(0, 0), jp2=False,
               color_space="unspecified", resolutions=4, codeblock=(64, 64), mode=0, irreversible=False, mct=None,
               rates=None, progression="LRCP", pocs=(), csty=0, tile=None, tile_offset=(0, 0), tile_parts=None,
               roi=None, precincts=None):
    """Encodes the component planes (2-D int arrays on each component's own grid) with OpenJPEG."""
    count = len(planes)
    subsampling = subsampling or [(1, 1)] * count
    parameters = (OpjComponentParameters * count)()
    for c, plane in enumerate(planes):
        dx, dy = subsampling[c]
        parameters[c].dx, parameters[c].dy = dx, dy
        parameters[c].h, parameters[c].w = plane.shape
        parameters[c].x0 = -(-offset[0] // dx)
        parameters[c].y0 = -(-offset[1] // dy)
        parameters[c].prec, parameters[c].bpp, parameters[c].sgnd = precision, precision, int(signed)
    image = library.opj_image_create(count, parameters, COLOR_SPACES[color_space])
    reference_height, reference_width = planes[0].shape
    image.contents.x0, image.contents.y0 = offset
    image.contents.x1 = offset[0] + reference_width
    image.contents.y1 = offset[1] + reference_height
    for c, plane in enumerate(planes):
        flat = np.ascontiguousarray(plane, dtype=np.int32).ravel()
        ctypes.memmove(image.contents.comps[c].data, flat.ctypes.data, flat.nbytes)

    p = OpjCParameters()
    library.opj_set_default_encoder_parameters(ctypes.byref(p))
    p.numresolution = resolutions
    p.cblockw_init, p.cblockh_init = codeblock
    p.mode = mode
    p.irreversible = int(irreversible)
    p.tcp_mct = bytes([int(count >= 3) if mct is None else mct])
    p.prog_order = PROGRESSIONS[progression]
    p.csty = csty
    p.cp_disto_alloc = 1
    rates = rates or [0]
    p.tcp_numlayers = len(rates)
    for i, rate in enumerate(rates):
        p.tcp_rates[i] = rate
    p.image_offset_x0, p.image_offset_y0 = offset
    if tile:
        p.tile_size_on = 1
        p.cp_tdx, p.cp_tdy = tile
        p.cp_tx0, p.cp_ty0 = tile_offset
    if tile_parts:
        p.tp_on = b"\x01"
        p.tp_flag = tile_parts.encode()
    if roi:
        p.roi_compno, p.roi_shift = roi
    if precincts:
        p.res_spec = len(precincts)
        p.csty |= 1
        for i, (pw, ph) in enumerate(precincts):
            p.prcw_init[i], p.prch_init[i] = pw, ph
    for i, (resno0, compno0, layno1, resno1, compno1, order) in enumerate(pocs):
        entry = p.POC[i]
        entry.tile = 1
        entry.resno0, entry.compno0, entry.layno1, entry.resno1, entry.compno1 = resno0, compno0, layno1, resno1, compno1
        entry.prg1 = PROGRESSIONS[order]
    p.numpocs = len(pocs)

    codec = library.opj_create_compress(2 if jp2 else 0)
    library.opj_set_error_handler(ctypes.c_void_p(codec), OPJ_ERROR_HANDLER, None)
    try:
        if not library.opj_setup_encoder(codec, ctypes.byref(p), image):
            raise RuntimeError(f"opj_setup_encoder failed for {path}")
        stream = library.opj_stream_create_default_file_stream(path.encode(), 0)
        ok = library.opj_start_compress(codec, image, stream) and library.opj_encode(codec, stream) and library.opj_end_compress(codec, stream)
        library.opj_stream_destroy(stream)
        if not ok:
            raise RuntimeError(f"OpenJPEG failed to encode {path}")
    finally:
        library.opj_destroy_codec(codec)
        library.opj_image_destroy(image)


def plane_set(width, height, channels, seed, precision=8, signed=False, subsampling=None):
    """Synthetic component planes, each on its own (possibly subsampled) grid."""
    maximum = (1 << precision) - 1
    full = synthetic(width, height, channels, seed, maximum)
    planes = []
    for c in range(channels):
        dx, dy = (subsampling or [(1, 1)] * channels)[c]
        plane = full[::dy, ::dx, c]
        planes.append(plane - (1 << (precision - 1)) if signed else plane)
    return planes


# --- cases ---------------------------------------------------------------------------------------------------------

def pillow_cases():
    """(name, image, save options, extension)."""
    return [
        ("lossless-rgb", pillow_image(37, 29, "RGB", 1), {}, "jp2"),
        ("lossless-gray", pillow_image(17, 23, "L", 2), {}, "jp2"),
        ("lossless-rgba", pillow_image(24, 20, "RGBA", 3), {}, "jp2"),
        ("lossless-gray-alpha", pillow_image(21, 18, "LA", 4), {}, "jp2"),
        ("lossless-rgb-mct", pillow_image(33, 27, "RGB", 5), {"mct": 1}, "jp2"),
        ("lossy-rgb-rates", pillow_image(48, 40, "RGB", 6), {"irreversible": True, "quality_layers": [12], "mct": 1}, "jp2"),
        ("lossy-rgb-db-layers", pillow_image(40, 33, "RGB", 7),
         {"irreversible": True, "quality_mode": "dB", "quality_layers": [28, 36, 44]}, "jp2"),
        ("lossy-gray-layers", pillow_image(45, 31, "L", 8), {"irreversible": True, "quality_layers": [30, 8, 2]}, "jp2"),
        ("reversible-layers-rgb", pillow_image(36, 28, "RGB", 9), {"quality_layers": [40, 10, 3], "mct": 1}, "jp2"),
        ("tiles-rpcl", pillow_image(50, 37, "RGB", 10), {"tile_size": (16, 16), "progression": "RPCL", "mct": 1}, "jp2"),
        ("tiles-offset-pcrl", pillow_image(41, 35, "RGB", 11),
         {"tile_size": (20, 12), "tile_offset": (3, 5), "offset": (7, 9), "progression": "PCRL"}, "jp2"),
        ("precincts-cprl-rgba", pillow_image(64, 48, "RGBA", 12),
         {"precinct_size": (16, 16), "progression": "CPRL", "codeblock_size": (8, 8), "num_resolutions": 3}, "jp2"),
        ("precincts-rlcp-lossy", pillow_image(53, 39, "RGB", 13),
         {"precinct_size": (32, 32), "progression": "RLCP", "codeblock_size": (16, 8), "irreversible": True,
          "quality_layers": [20, 6], "mct": 1}, "jp2"),
        ("one-resolution-gray", pillow_image(19, 13, "L", 14), {"num_resolutions": 1}, "jp2"),
        ("six-resolutions-lossy", pillow_image(64, 64, "RGB", 15), {"num_resolutions": 6, "irreversible": True, "quality_layers": [10]}, "jp2"),
        ("raw-codestream-rgb", pillow_image(31, 22, "RGB", 16), {"no_jp2": True, "mct": 1}, "j2k"),
        ("raw-codestream-gray-plt", pillow_image(26, 34, "L", 17), {"no_jp2": True, "plt": True, "comment": "fixture"}, "j2k"),
        ("odd-tiny-rgb", pillow_image(3, 5, "RGB", 18), {"num_resolutions": 2}, "jp2"),
        # Big enough for the parallel tier-1 / wavelet / unpack paths, with widths that are no multiple of the vector width.
        ("parallel-lossless-rgb", pillow_image(171, 133, "RGB", 19), {"mct": 1}, "jp2"),
        ("parallel-lossy-rgb", pillow_image(187, 141, "RGB", 20), {"irreversible": True, "quality_layers": [8], "mct": 1}, "jp2"),
    ]


def openjpeg_cases(library, directory):
    """Encodes the cases Pillow cannot produce; returns their file names."""
    cases = [
        ("style-bypass-reset-lossy", "j2k", dict(planes=plane_set(40, 36, 3, 21), mode=0x01 | 0x02, irreversible=True, rates=[6])),
        ("style-termall-segsym", "j2k", dict(planes=plane_set(35, 30, 3, 22), mode=0x04 | 0x20, rates=[8, 1])),
        ("style-vsc-pterm", "j2k", dict(planes=plane_set(33, 41, 1, 23), mode=0x08 | 0x10, codeblock=(16, 16))),
        ("style-all-layers", "j2k", dict(planes=plane_set(44, 38, 3, 24), mode=0x3F, rates=[20, 5, 1], codeblock=(32, 16))),
        ("poc-sop-eph", "j2k", dict(planes=plane_set(40, 32, 3, 25), csty=0x06, rates=[10, 1],
                                    pocs=[(0, 0, 2, 2, 3, "RPCL"), (2, 0, 2, 6, 3, "CPRL")])),
        ("tile-parts-roi", "j2k", dict(planes=plane_set(48, 40, 3, 26), tile=(24, 24), tile_parts="R", roi=(0, 4), rates=[12])),
        ("subsampled-420-srgb", "jp2", dict(planes=plane_set(32, 24, 3, 27, subsampling=[(1, 1), (2, 2), (2, 2)]),
                                            subsampling=[(1, 1), (2, 2), (2, 2)], jp2=True, color_space="srgb", mct=0)),
        ("subsampled-odd-srgb", "jp2", dict(planes=plane_set(27, 19, 3, 28, subsampling=[(1, 1), (2, 1), (1, 2)]),
                                            subsampling=[(1, 1), (2, 1), (1, 2)], jp2=True, color_space="srgb", mct=0)),
        ("precision12-gray", "j2k", dict(planes=plane_set(30, 22, 1, 29, precision=12), precision=12)),
        ("precision12-rgb-lossy", "j2k", dict(planes=plane_set(30, 22, 3, 30, precision=12), precision=12, irreversible=True, rates=[8])),
        ("precision4-gray", "jp2", dict(planes=plane_set(25, 20, 1, 31, precision=4), precision=4, jp2=True, color_space="gray")),
        ("signed-rgb", "j2k", dict(planes=plane_set(28, 26, 3, 32, signed=True), signed=True)),
    ]
    names = []
    for name, extension, options in cases:
        path = os.path.join(directory, f"{name}.{extension}")
        opj_encode(library, path, **options)
        names.append(f"{name}.{extension}")
    return names


def pillow_reference(path):
    """Pillow's decode of path, as the decoder must reproduce it."""
    with Image.open(path) as image:
        target = "L" if image.mode in ("L", "LA", "I;16") else "RGB"
        return image.convert(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", default="/tmp/jpeg2k.bin", help="the ONNX conformance JP2 image")
    parser.add_argument("--raw-dir", help="also write raw expected pixels and a manifest here")
    args = parser.parse_args()
    os.makedirs(FIXTURES, exist_ok=True)
    files = []
    for name, image, options, extension in pillow_cases():
        file_name = f"{name}.{extension}"
        image.save(os.path.join(FIXTURES, file_name), "JPEG2000", **options)
        files.append(file_name)
    files.extend(openjpeg_cases(load_openjpeg(), FIXTURES))
    shutil.copyfile(args.onnx, os.path.join(FIXTURES, "onnx-conformance-rgb.jp2"))
    files.append("onnx-conformance-rgb.jp2")

    manifest = []
    for file_name in files:
        path = os.path.join(FIXTURES, file_name)
        reference = pillow_reference(path)
        stem = os.path.splitext(file_name)[0]
        reference.save(os.path.join(FIXTURES, f"{stem}.png"), optimize=True)
        if args.raw_dir:
            os.makedirs(args.raw_dir, exist_ok=True)
            raw = os.path.join(args.raw_dir, f"{stem}.raw")
            np.asarray(reference).tofile(raw)
            channels = 1 if reference.mode == "L" else 3
            manifest.append(f"{stem} {path} {raw} {reference.width} {reference.height} {channels}")
    if args.raw_dir:
        with open(os.path.join(args.raw_dir, "manifest.txt"), "w") as handle:
            handle.write("\n".join(manifest) + "\n")
    total = sum(os.path.getsize(os.path.join(FIXTURES, f)) for f in os.listdir(FIXTURES))
    print(f"{len(files)} cases, {total} bytes in {FIXTURES}")


if __name__ == "__main__":
    main()
