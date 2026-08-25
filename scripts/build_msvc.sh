#!/bin/bash
# 设置 MSVC + Windows SDK 环境后编译 ml crate（CUDA）
set -e

# PATH 用 Git Bash 的 /c/... 风格；LIB/INCLUDE 用 Windows 反斜杠风格
MSVC_UNIX="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207"

export PATH="$MSVC_UNIX/bin/Hostx64/x64:$PATH"
# CUDA 13.3 的 CCCL(Thrust/CUB) 要求 MSVC 标准预处理器，用 /Zc:preprocessor 切换
export NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"
export LIB='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\lib\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\um\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\ucrt\x64'
export INCLUDE='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\include;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\um;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\ucrt;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\shared'

echo "=== 验证 cl.exe ==="
which cl

echo "=== 开始编译 ml (CUDA) ==="
cargo build -p ml 2>&1
