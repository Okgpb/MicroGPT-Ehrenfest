"""Shared hardware and package inventory for reproducible runs."""

import ctypes
import os
import platform
import shutil
import subprocess

import matplotlib
import numpy as np
import torch


def system_ram():
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *((key, ctypes.c_ulonglong) for key in
                          ("total", "available", "page", "page_free", "virtual", "virtual_free", "extra"))]
        status = Memory()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total_bytes": status.total, "available_bytes": status.available}
    elif hasattr(os, "sysconf"):
        page = os.sysconf("SC_PAGE_SIZE")
        return {"total_bytes": os.sysconf("SC_PHYS_PAGES") * page,
                "available_bytes": os.sysconf("SC_AVPHYS_PAGES") * page}
    return {}


def inventory(root, device, dtype):
    gpu = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(device if device.type == "cuda" else None)
        gpu = {"name": torch.cuda.get_device_name(), "free_bytes": free, "total_bytes": total,
               "capability": list(torch.cuda.get_device_capability())}
    driver = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        driver = result.stdout.strip() or None
    processor = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"platform": platform.platform(), "cpu": processor, "logical_cpus": os.cpu_count(),
            "ram": system_ram(), "disk_free_bytes": shutil.disk_usage(root).free,
            "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
            "gpu": gpu, "driver": driver, "device": str(device), "precision": str(dtype)}
