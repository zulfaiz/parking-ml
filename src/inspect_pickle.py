import pickletools
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
print("Ukuran:", len(data), "byte")

STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
           "SHORT_BINSTRING", "BINSTRING", "STRING"}
strings, globals_found = set(), set()
try:
    for op, arg, pos in pickletools.genops(data):
        if op.name == "PROTO":
            print("Protokol pickle:", arg)
        elif op.name in STR_OPS and isinstance(arg, str):
            strings.add(arg)
        elif op.name == "GLOBAL":
            globals_found.add(arg.replace(" ", "."))
except Exception as e:
    print("Gagal membaca struktur file:", e)

modul = sorted(s for s in strings if "." in s and " " not in s and len(s) < 80
               and s.split(".")[0].isidentifier())
print("\nNama modul/kelas yang tertulis di dalam file:")
for s in modul[:40]:
    print("  ", s)
for g in sorted(globals_found):
    print("  (GLOBAL)", g)

BAHAYA = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "importlib", "runpy",
          "pty", "ctypes", "webbrowser", "urllib", "requests", "http", "marshal", "types",
          "system", "popen", "eval", "exec", "__import__", "compile", "Popen", "check_output"}
curiga = sorted(s for s in strings | globals_found if s in BAHAYA or s.split(".")[0] in BAHAYA)
print("\nTeks yang perlu dicek:" if curiga else "\nTidak ada teks seperti os/subprocess/eval/exec di dalam file.")
for s in curiga:
    print("  ", s)
if "builtins" in strings:
    print("Catatan: ada 'builtins' (sering muncul di model biasa, kirim ke aku untuk dinilai).")