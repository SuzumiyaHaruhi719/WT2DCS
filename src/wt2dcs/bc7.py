"""One helper process of dds.Press: blocks of an RGBA picture come in on stdin (width, height, bytes), BC7 goes out. Imports next to nothing: it takes 10 MB."""
import struct, sys
import etcpak

if __name__ == "__main__":
    i, o = sys.stdin.buffer, sys.stdout.buffer
    while True:
        h = i.read(8)
        if len(h) < 8: break
        w, n = struct.unpack("<II", h); b = etcpak.compress_bc7(i.read(w*n*4), w, n); o.write(struct.pack("<I", len(b))); o.write(b); o.flush()
