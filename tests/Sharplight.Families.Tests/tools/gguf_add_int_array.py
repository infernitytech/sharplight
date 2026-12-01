"""Copy a GGUF with one i32-array key added (header rewritten, tensor data copied as is)."""
import struct, sys, shutil
src, dst, key, vals = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
f = open(src, "rb")
magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rs(): n = struct.unpack("<Q", f.read(8))[0]; return f.read(n)
def skip(t):
    if t == 8: rs()
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(n): rs()
        else: f.seek(SZ[et] * n, 1)
    else: f.seek(SZ[t], 1)
align = 32
for _ in range(nkv):
    k = rs(); assert k.decode() != key
    t = struct.unpack("<I", f.read(4))[0]
    if k == b"general.alignment": align = struct.unpack("<I", f.read(4))[0]
    else: skip(t)
kvend = f.tell()
for _ in range(nt):
    rs(); nd = struct.unpack("<I", f.read(4))[0]; f.seek(8 * nd + 4 + 8, 1)
infoend = f.tell()
data = (infoend + align - 1) // align * align
new = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<IIQ", 9, 5, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
with open(dst, "wb") as o:
    o.write(struct.pack("<IIQQ", magic, ver, nt, nkv + 1))
    f.seek(24); o.write(f.read(kvend - 24)); o.write(new); o.write(f.read(infoend - kvend))
    o.write(b"\0" * (-o.tell() % align))
    f.seek(data); shutil.copyfileobj(f, o, 64 << 20)
