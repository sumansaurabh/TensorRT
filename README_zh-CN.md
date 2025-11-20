[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![Documentation](https://img.shields.io/badge/TensorRT-documentation-brightgreen.svg)](https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html)

# TensorRT 开源软件

本仓库包含 NVIDIA TensorRT 的开源软件 (OSS) 组件。包括 TensorRT 插件和解析器（Caffe 和 ONNX）的源代码，以及演示 TensorRT 平台使用和功能的示例应用程序。这些开源软件组件是 TensorRT 正式版 (GA) 的一个子集，包含一些扩展和错误修复。

* 有关 TensorRT-OSS 的代码贡献，请参阅我们的[贡献指南](CONTRIBUTING.md)和[编码规范](CODING-GUIDELINES.md)。
* 有关 TensorRT-OSS 版本中新增内容和更新的摘要，请参阅[更新日志](CHANGELOG.md)。
* 商务咨询，请联系 [researchinquiries@nvidia.com](mailto:researchinquiries@nvidia.com)
* 媒体和其他咨询，请联系 Hector Marinez：[hmarinez@nvidia.com](mailto:hmarinez@nvidia.com)


# 构建

## 前置要求
要构建 TensorRT-OSS 组件，您首先需要以下软件包。

**TensorRT GA 版本**
* [TensorRT](https://developer.nvidia.com/nvidia-tensorrt-download) v8.2.0.6

**系统软件包**
* [CUDA](https://developer.nvidia.com/cuda-toolkit)
  * 推荐版本：
  * cuda-11.4.x + cuDNN-8.2
  * cuda-10.2 + cuDNN-8.2
* [GNU make](https://ftp.gnu.org/gnu/make/) >= v4.1
* [cmake](https://github.com/Kitware/CMake/releases) >= v3.13
* [python](<https://www.python.org/downloads/>) >= v3.6.9
* [pip](https://pypi.org/project/pip/#history) >= v19.0
* 基本工具
  * [git](https://git-scm.com/downloads)、[pkg-config](https://www.freedesktop.org/wiki/Software/pkg-config/)、[wget](https://www.gnu.org/software/wget/faq.html#download)、[zlib](https://zlib.net/)

**可选软件包**
* 容器化构建
  * [Docker](https://docs.docker.com/install/) >= 19.03
  * [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-docker)
* 工具链和 SDK
  * （Jetson 平台交叉编译）[NVIDIA JetPack](https://developer.nvidia.com/embedded/jetpack) >= 4.6（目前仅支持 TensorRT 8.0.1）
  * （Windows 构建）[Visual Studio](https://visualstudio.microsoft.com/vs/older-downloads/) 2017 社区版或企业版
  * （QNX 平台交叉编译）[QNX Toolchain](https://blackberry.qnx.com/en)
* PyPI 软件包（用于演示应用程序/测试）
  * [onnx](https://pypi.org/project/onnx/) 1.9.0
  * [onnxruntime](https://pypi.org/project/onnxruntime/) 1.8.0
  * [tensorflow-gpu](https://pypi.org/project/tensorflow/) >= 2.5.1
  * [Pillow](https://pypi.org/project/Pillow/) >= 8.3.2
  * [pycuda](https://pypi.org/project/pycuda/) < 2021.1
  * [numpy](https://pypi.org/project/numpy/)
  * [pytest](https://pypi.org/project/pytest/)
* 代码格式化工具（供贡献者使用）
  * [Clang-format](https://clang.llvm.org/docs/ClangFormat.html)
  * [Git-clang-format](https://github.com/llvm-mirror/clang/blob/master/tools/clang-format/git-clang-format)

  > 注意：[onnx-tensorrt](https://github.com/onnx/onnx-tensorrt)、[cub](http://nvlabs.github.io/cub/) 和 [protobuf](https://github.com/protocolbuffers/protobuf.git) 软件包会随 TensorRT OSS 一起下载，无需单独安装。

## 下载 TensorRT 构建版本

1. #### 下载 TensorRT OSS
	```bash
	git clone -b master https://github.com/nvidia/TensorRT TensorRT
	cd TensorRT
	git submodule update --init --recursive
	```

2. #### （可选 - 如果不使用 TensorRT 容器）指定 TensorRT GA 发布版本

    如果使用 TensorRT OSS 构建容器，TensorRT 库已预安装在 `/usr/lib/x86_64-linux-gnu` 下，您可以跳过此步骤。

    否则，请从 [NVIDIA 开发者专区](https://developer.nvidia.com/nvidia-tensorrt-download)下载并解压 TensorRT GA 版本。

    **示例：Ubuntu 18.04 x86-64 平台，使用 cuda-11.4**

    ```bash
    cd ~/Downloads
    tar -xvzf TensorRT-8.2.0.6.Linux.x86_64-gnu.cuda-11.4.cudnn8.2.tar.gz
    export TRT_LIBPATH=`pwd`/TensorRT-8.2.0.6
    ```

    **示例：Windows x86-64 平台，使用 cuda-11.4**

    ```powershell
    cd ~\Downloads
    Expand-Archive .\TensorRT-8.2.0.6.Windows10.x86_64.cuda-11.4.cudnn8.2.zip
    $Env:TRT_LIBPATH = '$(Get-Location)\TensorRT-8.2.0.6'
    $Env:PATH += 'C:\Program Files (x86)\Microsoft Visual Studio\2017\Professional\MSBuild\15.0\Bin\'
    ```


3. #### （可选 - 仅适用于 Jetson 构建）下载 JetPack SDK
    1. 下载并启动 JetPack SDK 管理器。使用您的 NVIDIA 开发者账户登录。
    2. 选择平台和目标操作系统（例如：Jetson AGX Xavier，`Linux Jetpack 4.6`），然后点击继续。
    3. 在 `下载和安装选项` 下更改下载文件夹，并选择 `立即下载，稍后安装`。同意许可条款并点击继续。
    4. 将解压的文件移动到 `<TensorRT-OSS>/docker/jetpack_files` 文件夹中。


## 设置构建环境

对于 Linux 平台，我们建议您按照下面的说明生成一个用于构建 TensorRT OSS 的 Docker 容器。对于原生构建（例如在 Windows 上），请安装[前置要求](#前置要求)中的*系统软件包*。

1. #### 生成 TensorRT-OSS 构建容器
    可以使用提供的 Dockerfile 和构建脚本生成 TensorRT-OSS 构建容器。该构建容器已配置为可直接构建 TensorRT OSS。

    **示例：Ubuntu 18.04 x86-64 平台，使用 cuda-11.4.2（默认）**
    ```bash
    ./docker/build.sh --file docker/ubuntu-18.04.Dockerfile --tag tensorrt-ubuntu18.04-cuda11.4
    ```
    **示例：CentOS/RedHat 7 x86-64 平台，使用 cuda-10.2**
    ```bash
    ./docker/build.sh --file docker/centos-7.Dockerfile --tag tensorrt-centos7-cuda10.2 --cuda 10.2
    ```
    **示例：Ubuntu 18.04 为 Jetson (aarch64) 交叉编译，使用 cuda-10.2（JetPack SDK）**
    ```bash
    ./docker/build.sh --file docker/ubuntu-cross-aarch64.Dockerfile --tag tensorrt-jetpack-cuda10.2 --cuda 10.2
    ```

2. #### 启动 TensorRT-OSS 构建容器
    **示例：Ubuntu 18.04 构建容器**
	```bash
	./docker/launch.sh --tag tensorrt-ubuntu18.04-cuda11.4 --gpus all
	```
	> 注意：
	1. 使用与步骤 1 中生成的构建容器相对应的 `--tag`。
	2. 在构建容器内进行 GPU 访问（运行 TensorRT 应用程序）需要 [NVIDIA Container Toolkit](#前置要求)。
	3. Ubuntu 构建容器的 `sudo` 密码是 'nvidia'。
	4. 使用 `--jupyter <端口>` 指定端口号以启动 Jupyter notebook。

## 构建 TensorRT-OSS
* 生成 Makefile 或 VS 项目（Windows）并构建。

    **示例：Linux (x86-64) 构建，使用默认 cuda-11.4.2**
	```bash
	cd $TRT_OSSPATH
	mkdir -p build && cd build
	cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
	make -j$(nproc)
	```
    **示例：Jetson (aarch64) 原生构建，使用 cuda-10.2**
    ```bash
    cd $TRT_OSSPATH
    mkdir -p build && cd build
    cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out -DTRT_PLATFORM_ID=aarch64 -DCUDA_VERSION=10.2
    CC=/usr/bin/gcc make -j$(nproc)
    ```
    > 注意：对于原生 `aarch64` 构建 protobuf，必须通过 `CC=` 显式指定 C 编译器。

    **示例：Ubuntu 18.04 为 Jetson (arm64) 交叉编译，使用 cuda-10.2（JetPack）**
	```bash
	cd $TRT_OSSPATH
	mkdir -p build && cd build
	cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out -DCMAKE_TOOLCHAIN_FILE=$TRT_OSSPATH/cmake/toolchains/cmake_aarch64.toolchain -DCUDA_VERSION=10.2
	make -j$(nproc)
	```
    **示例：Windows (x86-64) 在 Powershell 中构建**
	```powershell
	cd $Env:TRT_OSSPATH
	mkdir -p build ; cd build
	cmake .. -DTRT_LIB_DIR=$Env:TRT_LIBPATH -DTRT_OUT_DIR='$(Get-Location)\out' -DCMAKE_TOOLCHAIN_FILE=..\cmake\toolchains\cmake_x64_win.toolchain
	msbuild ALL_BUILD.vcxproj
	```
	> 注意：
	1. CMake 使用的默认 CUDA 版本是 11.4.2。要覆盖此版本（例如改为 10.2），请在 cmake 命令后附加 `-DCUDA_VERSION=10.2`。
	2. 如果示例在 CentOS7 上链接失败，请创建此符号链接：`ln -s $TRT_OUT_DIR/libnvinfer_plugin.so $TRT_OUT_DIR/libnvinfer_plugin.so.8`
* 必需的 CMake 构建参数：
	- `TRT_LIB_DIR`：包含库的 TensorRT 安装目录路径。
	- `TRT_OUT_DIR`：生成的构建产物将被复制到的输出目录。
* 可选的 CMake 构建参数：
	- `CMAKE_BUILD_TYPE`：指定生成的二进制文件是用于发布还是调试（包含调试符号）。值包括 [`Release`] | `Debug`
	- `CUDA_VERISON`：目标 CUDA 版本，例如 [`11.4.2`]。
	- `CUDNN_VERSION`：目标 cuDNN 版本，例如 [`8.2`]。
	- `PROTOBUF_VERSION`：要使用的 Protobuf 版本，例如 [`3.0.0`]。注意：更改此项不会配置 CMake 使用系统版本的 Protobuf，而是配置 CMake 下载并尝试构建该版本。
	- `CMAKE_TOOLCHAIN_FILE`：用于交叉编译的工具链文件路径。
	- `BUILD_PARSERS`：指定是否应构建解析器，例如 [`ON`] | `OFF`。如果关闭，CMake 将尝试查找预编译版本的解析器库以用于编译示例。首先在 `${TRT_LIB_DIR}` 中查找，然后在系统中查找。如果构建类型是 Debug，则在可用的情况下会优先使用库的调试版本而不是发布版本。
	- `BUILD_PLUGINS`：指定是否应构建插件，例如 [`ON`] | `OFF`。如果关闭，CMake 将尝试查找预编译版本的插件库以用于编译示例。首先在 `${TRT_LIB_DIR}` 中查找，然后在系统中查找。如果构建类型是 Debug，则在可用的情况下会优先使用库的调试版本而不是发布版本。
	- `BUILD_SAMPLES`：指定是否应构建示例，例如 [`ON`] | `OFF`。
	- `GPU_ARCHS`：要针对的 GPU (SM) 架构。默认情况下，我们为所有主要 SM 生成 CUDA 代码。可以在此处以带引号的空格分隔列表形式指定特定的 SM 版本，以减少编译时间和二进制文件大小。NVIDIA GPU 的计算能力表可以在[这里](https://developer.nvidia.com/cuda-gpus)找到。示例：
        - NVidia A100：`-DGPU_ARCHS="80"`
        - Tesla T4、GeForce RTX 2080：`-DGPU_ARCHS="75"`
        - Titan V、Tesla V100：`-DGPU_ARCHS="70"`
        - 多个 SM：`-DGPU_ARCHS="80 75"`
	- `TRT_PLATFORM_ID`：在非 Linux/x86 平台上进行裸机构建（与容器化交叉编译不同）必须明确指定目标平台。当前支持的选项：`x86_64`（默认）、`aarch64`

# 参考资料

## TensorRT 资源

* [TensorRT 开发者主页](https://developer.nvidia.com/tensorrt)
* [TensorRT 快速入门指南](https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/index.html)
* [TensorRT 开发者指南](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
* [TensorRT 示例支持指南](https://docs.nvidia.com/deeplearning/tensorrt/sample-support-guide/index.html)
* [TensorRT ONNX 工具](https://docs.nvidia.com/deeplearning/tensorrt/index.html#tools)
* [TensorRT 讨论论坛](https://devtalk.nvidia.com/default/board/304/tensorrt/)
* [TensorRT 发行说明](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

## 已知问题

* 无
