# 复现上游 PlaSiC 的一天

本算例对应教程 §1.1，用于检查原版 PlaSiC 能否从冷启动连续积分一个模式日。它可以作为阅读后续章节时的参照。运行在 WSL Ubuntu 24.04 x86-64 下完成，使用 GCC 13.3.0、SHTns 3.7.5（关闭 OpenMP）、FFTW3 3.3.10、NetCDF-C 4.9.2 和 LAPACK 3.12.0。

## 从上游构建

准备 C11 编译器、GNU Make、FFTW3、NetCDF-C、BLAS、LAPACK 和 SHTns。若 SHTns 使用自定义前缀，设置 `SHTNS_PREFIX` 指向包含 `include/shtns.h` 和 `lib/libshtns.a` 的目录。若其余库也安装在独立目录，可向 Make 传递 `FFTW_CFLAGS`、`FFTW_LIBS`、`NETCDF_CFLAGS`、`NETCDF_LIBS`、`LAPACK_LIBS`，并在运行时设置相应共享库搜索路径。此次验证仅为依赖指定了搜索路径，上游源文件保持原样。[上游依赖与安装说明](https://github.com/sunmoumou1/PlaSiC/blob/6f37122ee3039939483eca08f72f070d206efac2/INSTALL.md)

```sh
git clone https://github.com/sunmoumou1/PlaSiC.git
cd PlaSiC
git checkout --detach 6f37122ee3039939483eca08f72f070d206efac2
make -C src -j4 all MPI=0 NPRO=1 NLAT=32 NLEV=10 BUILD_DIR=../build/T21_serial
mkdir -p ref-frames
cd src
../build/T21_serial/plasic.x --steps 48 --co2-ppm 280 --start-year 2000 \
    --frame-interval 12 --progress-interval 12 \
    --frames ../ref-frames/fields.dat --progress ../ref-frames/progress.jsonl \
    --output ../ref-frames/final.restart
```

显式给出 `NPRO=1` 是因为该提交的 Makefile 默认进程数为 2，单进程运行需要编译时也指定 1。构建目录可以避免复用其他配置的目标文件。从 `src` 启动，程序会读取 `data/surface/T21` 中的八个地表场。实验固定 CO₂ 为 280 ppm，使用 T21 默认的 30 分钟步长。深海维度使用默认的 16 层。

## 核对输出

进度文件最后一行应显示已走完 48 步，模式时间达到 2000-01-02 00:00。每 6 小时输出一次，四个输出时次各有 37 个场。实际运行已逐个解码所有单精度数值、检查有限性，并核对逐记录校验和和极值。端点数值、形状和本次文件指纹见同目录的 `reference-evidence.json`。跨硬件、数学库或编译器复现时，可比较结构与数值范围；一天的冷启动输出只用于运行检查。
