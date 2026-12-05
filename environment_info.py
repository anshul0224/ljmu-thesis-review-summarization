"""
environment_info.py - records the hardware and software used for the experiments

What it does
    Prints (and saves to environment_info.txt) the details Section 4.x "Experimental
    Hardware and Software" needs: operating system, CPU model, cores, RAM, Python version,
    versions of the libraries used in this project, and the size of each GGUF model file
    found in the "models" folder.

How to run
    Put this file in C:\\Users\\Anshul\\Desktop\\dataset and run:
        python environment_info.py
    Run it on the same computer that generated the summaries.
"""

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

PACKAGES = ["llama-cpp-python", "sentence-transformers", "torch", "transformers", "scikit-learn",
            "pandas", "numpy", "scipy", "matplotlib"]


def cpu_name():
    try:
        if sys.platform.startswith("win"):
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except Exception:
        return None


def ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        pass
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / 1024 ** 3
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 1024 ** 3
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return None


def main():
    here = Path(__file__).resolve().parent
    lines = ["EXPERIMENTAL ENVIRONMENT", "=" * 60]
    lines.append(f"Operating system : {platform.system()} {platform.release()} ({platform.version()})")
    lines.append(f"Machine          : {platform.machine()}")
    lines.append(f"CPU              : {cpu_name()}")
    pc = physical_cores()
    lines.append(f"CPU cores        : {pc if pc else 'n/a'} physical, {os.cpu_count()} logical")
    ram = ram_gb()
    lines.append(f"RAM              : {ram:.1f} GB" if ram else "RAM              : n/a")
    lines.append(f"Python           : {platform.python_version()}")
    lines.append("")
    lines.append("Library versions")
    for pkg in PACKAGES:
        try:
            lines.append(f"  {pkg:<22} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"  {pkg:<22} not installed")
    lines.append("")
    lines.append("GGUF model files")
    files = sorted(p for p in here.rglob("*.gguf") if p.is_file())
    if files:
        for f in files:
            lines.append(f"  {f.name:<45} {f.stat().st_size / 1024 ** 3:.2f} GB")
    else:
        lines.append("  none found under " + str(here))
    text = "\n".join(lines)
    print(text)
    (here / "environment_info.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {here / 'environment_info.txt'}")


if __name__ == "__main__":
    main()
